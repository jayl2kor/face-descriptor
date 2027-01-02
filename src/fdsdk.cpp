#include "motion.h"
#include "pipeline.h"
#include <chrono>
#include <cstring>
#include <new>

using namespace fd;
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
constexpr int candidate_cap = 2048;
bool valid_options(const fd_options& o) {
    return o.motion_regions >= 0 && o.motion_regions <= 8 && o.input_long >= 96 &&
           o.input_long <= 1280 && o.input_long % 32 == 0 && (o.square == 0 || o.square == 1) &&
           o.max_faces > 0 && o.max_faces <= FD_CAPACITY &&
           (!o.tile_size || (o.tile_size >= 128 && o.tile_size <= 4096)) && o.tile_budget >= 0 &&
           o.refine_interval >= 0 && o.hold_frames >= 0 && o.hold_frames <= 15 && o.score >= 0.01f &&
           o.score <= 1 && o.nms_iou > 0 && o.nms_iou < 1 && o.min_face >= 0 && o.min_face <= 16384 &&
           o.tile_overlap >= 0 && o.tile_overlap <= 0.5f;
}
float sigmoid(float v) {
    return 1.f / (1.f + std::exp(-v));
}
// Keep edge fragments only as a fallback when no intact view is available.
constexpr int fragment = -1;
bool stronger(const fd_face& a, const fd_face& b) {
    if ((a.source == fragment) != (b.source == fragment))
        return b.source == fragment;
    return a.score > b.score;
}
bool contained(const fd_face& a, const fd_face& b) {
    float w = std::min(a.x + a.width, b.x + b.width) - std::max(a.x, b.x);
    float h = std::min(a.y + a.height, b.y + b.height) - std::max(a.y, b.y);
    return w > 0 && h > 0 && w * h >= 0.65f * std::min(a.width * a.height, b.width * b.height);
}
} // namespace

void fd::RemainingRows::load(float* dst) {
    const auto tick = Clock::now();
    preprocess(image, window, dst);
    elapsed_ms = elapsed(tick);
}

void fd::RemainingRows::load_scan(float* dst) {
    const auto tick = Clock::now();
    preprocess_scan(image, window, dst);
    elapsed_ms = elapsed(tick);
}

struct fd_engine {
    fd_options options{};
    YuNet net;
    Tracker tracker;
    Snapshot prev;
    CloseSearch search;
    std::unique_ptr<MotionGrid> motion;
    uint64_t index = 0;
    int cursor = 0;
    int full_scans = 2;
    uint64_t last_ids[2]{};
    std::array<fd_face, candidate_cap> candidates;
    int used = 0;

    void decode(const fd_image& im, const Transform& t, Heads heads, int source, float threshold,
                fd_result& result) {
        const float sx = float(t.roi.w) / t.scaled_w, sy = float(t.roi.h) / t.scaled_h;
        const float min_logit =
            threshold >= 1.f ? 0.f : std::log(threshold * threshold / (1.f - threshold * threshold));
        for (int l = 0; l < 3; ++l) {
            const int stride = 8 << l, cols = t.width / stride;
            const float* p = heads.level[l];
            if (!p)
                break;
            for (int i = 0; i < cols * (t.height / stride); ++i, p += 16) {
                if (p[1] < min_logit || p[0] < min_logit)
                    continue;
                const float score = std::sqrt(sigmoid(p[0]) * sigmoid(p[1]));
                if (!(score >= threshold))
                    continue;
                const float col = float(i % cols), row = float(i / cols);
                const float cx = (col + p[2]) * stride - t.left, cy = (row + p[3]) * stride - t.top;
                if (!(cx >= 0 && cx < t.scaled_w && cy >= 0 && cy < t.scaled_h))
                    continue;
                const float hw = std::exp(p[4]) * (stride * 0.5f);
                const float hh = std::exp(p[5]) * (stride * 0.5f);
                if (!(hw > 0 && hw < t.width * 2 && hh > 0 && hh < t.height * 2))
                    continue;
                const float x1 = std::max(cx - hw, 0.f) * sx, y1 = std::max(cy - hh, 0.f) * sy;
                const float x2 = std::min(cx + hw, float(t.scaled_w)) * sx;
                const float y2 = std::min(cy + hh, float(t.scaled_h)) * sy;
                if (std::min(x2 - x1, y2 - y1) < options.min_face)
                    continue;
                if (used == candidate_cap) {
                    result.flags |= FD_OVERFLOW;
                    return;
                }
                fd_face& f = candidates[used++];
                f = {};
                f.x = x1 + t.roi.x;
                f.y = y1 + t.roi.y;
                f.width = x2 - x1;
                f.height = y2 - y1;
                f.score = score;
                f.source = source;
                if (source == FD_TILE || source == FD_MOTION) {
                    const int w = im.rotation % 180 ? im.height : im.width;
                    const int h = im.rotation % 180 ? im.width : im.height;
                    const float pad = std::max(2.f, 0.06f * std::min(f.width, f.height));
                    if ((t.roi.x > 0 && x1 < pad) || (t.roi.y > 0 && y1 < pad) ||
                        (t.roi.x + t.roi.w < w && x2 > t.roi.w - pad) ||
                        (t.roi.y + t.roi.h < h && y2 > t.roi.h - pad)) {
                        if (source == FD_MOTION) {
                            --used;
                            continue;
                        }
                        f.source = fragment;
                    }
                }
                for (int k = 0; k < 10; k += 2) {
                    f.points[k] = ((col + p[6 + k]) * stride - t.left) * sx + t.roi.x;
                    f.points[k + 1] = ((row + p[7 + k]) * stride - t.top) * sy + t.roi.y;
                }
                unrotate(f, im);
            }
        }
    }

    // Neighboring cells can swap rank at 96px. Average their geometry
    // within the same pass type, keeping the winning score and source.
    void fuse(int i) {
        auto& face = candidates[i];
        const auto anchor = face;
        float weight = 1;
        for (int k = i + 1; k < used; ++k) {
            const auto& peer = candidates[k];
            if (face.score - peer.score > .20f)
                break;
            if (face.source != peer.source || iou(anchor, peer) < .55f)
                continue;
            const float v = peer.score / face.score;
            weight += v;
            face.x += peer.x * v;
            face.y += peer.y * v;
            face.width += peer.width * v;
            face.height += peer.height * v;
            for (int j = 0; j < 10; ++j)
                face.points[j] += peer.points[j] * v;
        }
        if (weight == 1)
            return;
        face.x /= weight;
        face.y /= weight;
        face.width /= weight;
        face.height /= weight;
        for (float& p : face.points)
            p /= weight;
    }

    int suppress(fd_result& result) {
        std::sort(candidates.begin(), candidates.begin() + used, stronger);
        int keep = 0;
        for (int i = 0; i < used; ++i) {
            int j = 0;
            for (; j < keep; ++j)
                if (iou(candidates[i], candidates[j]) >= options.nms_iou ||
                    (candidates[i].source == fragment && contained(candidates[i], candidates[j])))
                    break;
            if (j < keep)
                continue;
            if (keep == FD_CAPACITY) {
                result.flags |= FD_OVERFLOW;
                break;
            }
            if (options.input_long == 96)
                fuse(i);
            candidates[keep++] = candidates[i];
        }
        for (int i = 0; i < keep; ++i)
            if (candidates[i].source == fragment)
                candidates[i].source = FD_TILE;
        return keep;
    }

    // Require two observations of the same people before switching. The
    // 32px local verifier has a lower score range than the full detectors.
    bool strong_tracks(int longest) const {
        if (tracker.count < 1 || tracker.count > 2)
            return false;
        for (int i = 0; i < tracker.count; ++i) {
            const auto& f = tracker.active[i].face;
            // Once both people are tracked the second, more distant face
            // can also be checked in a small, face-centered crop.
            const float minimum = tracker.count == 2 ? 2.5f : 4.f;
            const float threshold = full_scans ? .65f : (f.source == FD_MOTION ? .33f : .50f);
            if (f.source == FD_PREDICTED || f.score < threshold ||
                std::min(f.width, f.height) * 80 < longest * minimum)
                return false;
        }
        return true;
    }

    // The 32px crops put the upper edge about 5% too high on calibration
    // faces. Recenter along the upright axis and limit shrinkage on repeated
    // crops. Never expand past the previous height or the image boundary.
    static bool correct_local_box(const fd_image& im, const fd_face& old, fd_face& f) {
        const bool sideways = im.rotation % 180 != 0;
        float& top = sideways ? f.x : f.y;
        float& size = sideways ? f.width : f.height;
        const float previous = sideways ? old.width : old.height;
        const int extent = sideways ? im.width : im.height;
        const float grow = std::clamp(previous - size, 0.f, .10f * size);
        const float shift = .05f * size;
        top += im.rotation >= 180 ? -(shift + grow) : shift;
        size += grow;
        if (top < 0) {
            size += top;
            top = 0;
        }
        size = std::min(size, extent - top);
        return size > 0;
    }

    // A second look at a small region can resolve a distant face even if
    // its features fell between the full-frame samples. Only return a face
    // verified on this image, never a prediction from a previous frame.
    template <class Pass>
    bool verify_track(const fd_image& im, int i, int cell, Pass& pass, fd_face& f) {
        const auto& old = tracker.active[i].face;
        if (cell >= 0) {
            f = candidates[cell];
            if (iou(f, old) >= .70f)
                return true;
            const float dx = (f.x + .5f * f.width) - (old.x + .5f * old.width);
            const float dy = (f.y + .5f * f.height) - (old.y + .5f * old.height);
            if (std::abs(dx) <= .31f * old.width && std::abs(dy) <= .31f * old.height &&
                tracker.patches[i].align(im, old, f) >= .97f)
                return true;
        }
        const int start = used;
        pass(near_track(im, old), 32, FD_MOTION);
        float best = 0;
        for (int j = start; j < used; ++j) {
            const auto& candidate = candidates[j];
            const float overlap = iou(candidate, old);
            const float quality = candidate.score + .87f * overlap;
            if (overlap >= .35f && quality > best) {
                best = quality;
                f = candidate;
            }
        }
        return best > 0 && correct_local_box(im, old, f) &&
               (iou(f, old) >= .56f || tracker.patches[i].align(im, old, f) >= .90f);
    }

    // The smaller detector can only confirm existing tracks. Recheck a
    // new region immediately on motion or high confidence. Static texture
    // can also score as a face, so retry persistent proposals every 20 frames.
    template <class Pass>
    bool confirmed(const fd_image& im, const Snapshot& current, Pass& pass, fd_face& proposal) {
        if (tracker.count < 1 || tracker.count > 2)
            return false;
        int best[2] = {-1, -1};
        float fit[2]{};
        for (int j = 0; j < used; ++j) {
            const auto& f = candidates[j];
            int k = 0;
            float overlap = 0;
            for (int i = 0; i < tracker.count; ++i) {
                float s = iou(f, tracker.active[i].face);
                if (s > overlap) {
                    k = i;
                    overlap = s;
                }
            }
            if (overlap < .15f) {
                if (f.score >= options.score && f.score > proposal.score &&
                    (index % 20 == 0 || f.score >= .93f || current.motion_in(prev, f)))
                    proposal = f;
                continue;
            }
            if (f.score < .50f)
                continue;
            float priority = overlap + .34f * f.score;
            if (priority > fit[k]) {
                fit[k] = priority;
                best[k] = j;
            }
        }
        if (proposal.score > 0)
            return false;
        fd_face selected[2];
        for (int i = 0; i < tracker.count; ++i)
            if (!verify_track(im, i, best[i], pass, selected[i]))
                return false;
        if (tracker.count > 1 && iou(selected[0], selected[1]) >= options.nms_iou)
            return false;
        used = tracker.count;
        std::copy_n(selected, used, candidates.begin());
        return true;
    }

    // Use the local detector only as a verifier. It must not independently
    // create a new track or overwrite the original candidate geometry.
    template <class Pass>
    bool verify_region(const fd_image& im, const fd_face& face, Pass& pass, int kept = 0) {
        const int first = used;
        pass(near_track(im, face), 32, FD_MOTION);
        const bool verified =
            std::any_of(candidates.begin() + first, candidates.begin() + used, [&](const fd_face& peer) {
                return supports_proposal(face, peer, candidates.data(), kept);
            });
        used = first;
        return verified;
    }

    // A weak third box can come from texture between two faces or from a
    // duplicate in another crop. Keep the two tracked people even when a
    // temporary score change puts one of them behind the new proposal.
    template <class Pass> int verify_extras(const fd_image& im, int count, Pass& pass) {
        int dst = 0, checks = 0;
        used = count;
        for (int i = 0; i < count; ++i) {
            const auto& f = candidates[i];
            if (checks < 2 && f.score >= options.score && f.score < .82f) {
                const bool extra = tracker.count == 2 ? iou(f, tracker.active[0].face) <= .50f &&
                                                            iou(f, tracker.active[1].face) <= .50f
                                                      : i >= 2;
                if (extra) {
                    ++checks;
                    if (!verify_region(im, f, pass, dst))
                        continue;
                }
            }
            candidates[dst++] = f;
        }
        return dst;
    }

    // Look outside the primary face for a second person. A motion crop can
    // cut through the first face or mistake a moving hand for a weak face.
    template <class Pass>
    void scan_motion(const fd_image& im, Rect region, const fd_face* primary, bool reduced,
                     bool first_frame, Pass& pass) {
        const int first = used;
        const bool tight = region.w < .40f * std::min(im.width, im.height);
        pass(region, first_frame && tight ? 128 : 96, FD_MOTION);
        if (!primary)
            return;
        const int end = used;
        int keep = first;
        fd_face strongest{};
        for (int i = first; i < end; ++i) {
            const auto& f = candidates[i];
            const float overlap = iou(f, *primary);
            if (reduced) {
                const auto& old = tracker.active[0].face;
                const float dx = 2 * (f.x - old.x) + f.width - old.width;
                const float dy = 2 * (f.y - old.y) + f.height - old.height;
                if ((std::abs(dx) < 1.05f * old.width && std::abs(dy) < 1.05f * old.height) ||
                    overlap >= .25f || contained(f, *primary))
                    continue;
            }
            if (overlap < .25f && f.score > strongest.score)
                strongest = f;
            candidates[keep++] = f;
        }
        used = keep;
        // Neighboring cells often report the same face. Check the strongest
        // proposal only once, retaining its original full crop geometry.
        if (strongest.score >= options.score && strongest.score < .74f &&
            !verify_region(im, strongest, pass)) {
            auto remaining = std::remove_if(
                candidates.begin() + first, candidates.begin() + keep,
                [&](const fd_face& peer) { return iou(strongest, peer) >= options.nms_iou; });
            used = int(remaining - candidates.begin());
        }
    }

    void run(const fd_image& im, int64_t ts, fd_result& out) {
        const auto start = Clock::now();
        const bool video = ts >= 0, swap = im.rotation % 180 != 0;
        const int w = swap ? im.height : im.width, h = swap ? im.width : im.height;
        out.width = im.width;
        out.height = im.height;
        out.timestamp_us = ts;
        Snapshot current;
        if (video)
            current.capture(im, ts);
        const bool reset = video && current.changed(prev);
        const float dt = video && !reset ? std::max(0.001f, (ts - prev.time) * 1e-6f) : 1.f / 30;
        if (reset) {
            fd_reset(this);
            out.flags |= FD_RESET;
        }
        const float threshold = video && tracker.count ? options.score * 0.65f : options.score;
        fd_times& times = out.times;
        times.acquire_ms = elapsed(start);
        used = 0;
        auto pass = [&](Rect r, int edge, int source) {
            auto tick = Clock::now();
            const auto t = Transform::make(r, edge, options.square != 0);
            RemainingRows input{im, t};
            auto heads = net.infer(input);
            times.inference_ms += elapsed(tick) - input.elapsed_ms;
            times.preprocess_ms += input.elapsed_ms;
            tick = Clock::now();
            // A 32px crop only verifies an existing proposal by overlap.
            // Its weaker scores can never create a new track on their own.
            decode(im, t, heads, source, edge == 32 ? .32f : threshold, out);
            times.decode_ms += elapsed(tick);
            if (!times.calls) {
                times.model_width = t.width;
                times.model_height = t.height;
            }
            times.calls++;
        };
        // Several small tracks would otherwise need one ROI call each. A single
        // higher-resolution pass also covers the space between those tracks.
        const int interval = options.refine_interval;
        int small = 0;
        if (video && motion && interval && options.input_long < 480) {
            for (int i = 0; i < tracker.count; ++i) {
                const auto& f = tracker.active[i].face;
                small += std::min(f.width, f.height) < 0.08f * std::min(w, h);
            }
        }
        const bool crowd = small >= 4;
        const int longest = std::max(w, h), shortest = std::min(w, h);
        const bool adaptive = video && options.input_long == 96 && !options.square && !crowd &&
                              shortest * 2 >= longest && shortest * 5 <= longest * 3;
        bool reduced = adaptive && !full_scans && dt < .1f;
        fd_face proposal{};
        if (reduced) {
            pass({0, 0, w, h}, 80, FD_GLOBAL);
            // Reacquire on the same image if any track is unresolved.
            if (!confirmed(im, current, pass, proposal)) {
                used = 0;
                full_scans = 2;
                reduced = false;
            }
        }
        if (!used)
            pass({0, 0, w, h}, crowd ? 480 : options.input_long, FD_GLOBAL);
        // Every call scans the entire current image. The close-up preset
        // can spend extra work on an empty scan, a missing track or a new face.
        if (!crowd && options.input_long == 96) {
            const auto end = candidates.begin() + used;
            const auto primary = std::max_element(
                candidates.begin(), end, [](const auto& a, const auto& b) { return a.score < b.score; });
            const bool multiple = (reduced && used == 2) ||
                                  (used > 1 && std::any_of(candidates.begin(), end, [&](const auto& f) {
                                       return f.score >= options.score && iou(f, *primary) < .25f;
                                   }));
            Rect region{};
            CloseSearch::Hint hint = CloseSearch::none;
            if (multiple || (used && options.max_faces == 1)) {
                if (video)
                    search.clear();
            } else {
                const fd_face* f = used ? &*primary : nullptr;
                hint = video ? search.propose(im, f, region) : CloseSearch{}.propose(im, f, region);
            }
            // A tracked small face fills enough of a 64px crop for YuNet.
            // Limit the number of extra crops even in a crowded image.
            int crops = 0;
            bool lost = false;
            for (int i = 0; video && i < tracker.count; ++i) {
                const auto& old = tracker.active[i];
                if (old.missed)
                    continue;
                const bool small_enough = std::max(old.face.width, old.face.height) < .41f * shortest;
                // Small faces in profile can give a weak, displaced box on
                // the full scan even though the tracker still matches it.
                const bool recheck = adaptive && !reduced && tracker.count == 2 && small_enough &&
                                     std::min(old.face.width, old.face.height) * 80 < 11 * longest;
                if (std::any_of(candidates.begin(), candidates.begin() + used, [&](const fd_face& f) {
                        return (!recheck || f.score >= .70f) && iou(old.face, f) > .2f;
                    }))
                    continue;
                if (crops == 2 || !small_enough) {
                    lost = true;
                    break;
                }
                pass(near_track(im, old.face), 64, FD_MOTION);
                ++crops;
            }
            if (!crops && !lost && hint == CloseSearch::local) {
                // Center the motion crop on the new proposal only when both
                // searches agree on the region. YuNet still has to detect it.
                if (proposal.score > 0 && tracker.count == 1 && primary != end &&
                    iou(*primary, proposal) < .15f) {
                    const Rect zoom = near_track(im, proposal);
                    const int dx = zoom.x + zoom.w / 2 - (region.x + region.w / 2);
                    const int dy = zoom.y + zoom.h / 2 - (region.y + region.h / 2);
                    if (2 * std::abs(dx) < region.w && 2 * std::abs(dy) < region.h)
                        region = zoom;
                }
                scan_motion(im, region, primary != end ? &*primary : nullptr, reduced,
                            adaptive && !index, pass);
            }
            const bool ambiguous = !crops && hint == CloseSearch::broad && primary != end &&
                                   (swap ? primary->height : primary->width) < .55f * std::min(w, h);
            if (lost || !used || ambiguous) {
                const bool quiet = hint == CloseSearch::none && !lost;
                const bool discover =
                    adaptive && !tracker.count && !used && !quiet && options.max_faces > 1;
                pass({0, 0, w, h}, quiet ? 224 : 320, FD_REFINED);
                // If the first scan was empty there was no primary face to
                // mask. Use the refined box to isolate a small second person.
                if (discover && used) {
                    const auto last = candidates.begin() + used;
                    const auto main =
                        std::max_element(candidates.begin(), last,
                                         [](const auto& a, const auto& b) { return a.score < b.score; });
                    if (std::none_of(candidates.begin(), last,
                                     [&](const auto& f) { return iou(f, *main) < .25f; })) {
                        search.clear();
                        if (search.propose(im, &*main, region) == CloseSearch::local)
                            scan_motion(im, region, &*main, false, !index, pass);
                    }
                }
            }
        }
        if (!crowd && video && interval && options.input_long < 640) {
            const bool full = index % interval == 0;
            if (full)
                pass({0, 0, w, h}, motion && options.input_long < 480 ? 480 : 640, FD_REFINED);
            int regions = 0;
            for (int i = 0; i < tracker.count; ++i) {
                const auto& old = tracker.active[i].face;
                bool seen = false;
                for (int j = 0; j < used; ++j) {
                    if (iou(old, candidates[j]) > 0.2f) {
                        seen = true;
                        break;
                    }
                }
                if (seen)
                    continue;
                if (regions == 4) {
                    if (!full)
                        pass({0, 0, w, h}, motion && options.input_long < 480 ? 480 : 640, FD_REFINED);
                    break;
                }
                float cx = old.x + old.width / 2, cy = old.y + old.height / 2;
                if (im.rotation == 90) {
                    std::swap(cx, cy);
                    cx = w - cx;
                } else if (im.rotation == 180) {
                    cx = w - cx;
                    cy = h - cy;
                } else if (im.rotation == 270) {
                    std::swap(cx, cy);
                    cy = h - cy;
                }
                int side = std::clamp(int(3 * std::max(old.width, old.height)), 128, std::min(w, h));
                int x = std::clamp(int(cx - side / 2), 0, w - side);
                int y = std::clamp(int(cy - side / 2), 0, h - side);
                pass({x, y, side, side}, 128, FD_REFINED);
                ++regions;
            }
        }
        if (video && motion && !crowd) {
            Rect windows[8];
            int count = motion->propose(im, reset, candidates.data(), used, tracker, windows,
                                        options.motion_regions);
            for (int i = 0; i < count; ++i)
                pass(windows[i], 192, FD_MOTION);
        }
        const int tile = options.tile_size;
        if (tile && std::max(w, h) > tile) {
            int step = int(tile * (1 - options.tile_overlap));
            int cols = 1 + (std::max(0, w - tile) + step - 1) / step;
            int rows = 1 + (std::max(0, h - tile) + step - 1) / step;
            int n = cols * rows,
                limit = video && options.tile_budget ? std::min(n, options.tile_budget) : n;
            if (limit < n)
                out.flags |= FD_PARTIAL_SCAN;
            const int tw = std::min(w, tile), th = std::min(h, tile);
            for (int i = 0; i < limit; ++i) {
                int j = video ? (cursor + i) % n : i;
                int x = std::min((j % cols) * step, w - tw), y = std::min((j / cols) * step, h - th);
                pass({x, y, tw, th}, std::min(640, options.input_long), FD_TILE);
                if (out.flags & FD_OVERFLOW)
                    break;
            }
            if (video)
                cursor = (cursor + limit) % n;
        }
        times.candidates = used;
        auto tick = Clock::now();
        int found = suppress(out);
        times.nms_ms = elapsed(tick);
        if (adaptive && found > 2 && found <= 4)
            found = verify_extras(im, found, pass);
        tick = Clock::now();
        if (video) {
            tracker.update(im, candidates.data(), found, options, ts, dt, out);
            if (adaptive) {
                // Track order can change when scores cross. Require the same
                // set of IDs on two consecutive frames before reducing again.
                uint64_t a = tracker.count ? tracker.active[0].face.id : 0;
                uint64_t b = tracker.count == 2 ? tracker.active[1].face.id : 0;
                if (a > b)
                    std::swap(a, b);
                if (a != last_ids[0] || b != last_ids[1] || dt >= .1f)
                    full_scans = std::max(2, full_scans);
                last_ids[0] = a;
                last_ids[1] = b;
                if (strong_tracks(longest))
                    full_scans = std::max(0, full_scans - 1);
                else
                    full_scans = std::max(2, full_scans);
            }
            prev = current;
            ++index;
            times.track_ms = elapsed(tick);
            tick = Clock::now();
        } else {
            out.available = found;
            out.count = std::min(options.max_faces, found);
            std::copy_n(candidates.begin(), out.count, out.faces);
        }
        if (out.available > out.count)
            out.flags |= FD_OVERFLOW;
        times.delivery_ms = elapsed(tick);
        times.total_ms = elapsed(start);
    }
};

std::shared_ptr<Arena> fd::share_arena(fd_engine* engine, size_t minimum, bool paired) {
    return engine->net.share(engine->options.input_long, minimum, paired);
}

extern "C" {
int fd_abi_version() {
    return FD_ABI_VERSION;
}
int fd_defaults(int mode, fd_options* o) {
    if (!o || mode < FD_FAST || mode > FD_PHOTO)
        return FD_INVALID;
    *o = {320, 0, 10, 0, 0, 0, 2, 0.62f, 0.35f, 0.f, 0.2f, 0};
    if (mode == FD_CLOSE) {
        o->input_long = 160;
    }
    if (mode == FD_ADAPTIVE) {
        o->motion_regions = 3;
        o->refine_interval = 30;
        o->score = 0.55f;
    }
    if (mode == FD_PHOTO) {
        o->input_long = 640;
        o->score = 0.5f;
        o->max_faces = FD_CAPACITY;
    }
    if (mode == FD_BALANCED) {
        o->input_long = 416;
        o->score = 0.55f;
    }
    if (mode == FD_ACCURATE) {
        o->input_long = 640;
        o->score = 0.5f;
        o->tile_size = 640;
        o->max_faces = FD_CAPACITY;
    }
    return FD_OK;
}
int fd_create(const char* path, const fd_options* options, fd_engine** out) {
    if (!out)
        return FD_INVALID;
    *out = nullptr;
    if (!path || !options || !valid_options(*options))
        return FD_INVALID;
    try {
        std::unique_ptr<fd_engine> engine(new fd_engine);
        if (!engine->net.load(path, options->input_long == 96 && !options->square))
            return FD_MODEL_ERROR;
        engine->options = *options;
        if (options->motion_regions)
            engine->motion.reset(new MotionGrid);
        *out = engine.release();
        return FD_OK;
    } catch (const std::bad_alloc&) {
        return FD_NO_MEMORY;
    }
}
void fd_destroy(fd_engine* engine) {
    delete engine;
}
const char* fd_backend() {
    return YuNet::backend();
}
size_t fd_memory_bytes(const fd_engine* engine) {
    return engine ? sizeof(fd_engine) + engine->net.bytes() + (engine->motion ? sizeof(MotionGrid) : 0)
                  : 0;
}
void fd_reset(fd_engine* e) {
    if (!e)
        return;
    e->tracker.count = 0;
    e->search.clear();
    e->index = 0;
    e->cursor = 0;
    e->full_scans = 2;
    e->last_ids[0] = e->last_ids[1] = 0;
    e->prev = {};
}
}

namespace {
int call(fd_engine* e, const fd_image* im, int64_t ts, fd_result* result) {
    if (!result)
        return FD_INVALID;
    *result = {};
    if (!e || !im || ts < -1 || !valid_image(*im)) {
        result->flags = FD_INVALID_RESULT;
        return FD_INVALID;
    }
    try {
        e->run(*im, ts, *result);
        return FD_OK;
    } catch (const std::bad_alloc&) {
        result->flags = FD_INVALID_RESULT;
        return FD_NO_MEMORY;
    }
}
} // namespace
extern "C" {
int fd_detect(fd_engine* e, const fd_image* im, fd_result* result) {
    return call(e, im, -1, result);
}
int fd_process(fd_engine* e, const fd_image* im, int64_t ts, fd_result* result) {
    return call(e, im, ts < 0 ? -2 : ts, result);
}

int fd_redact_bgr(uint8_t* bgr, int w, int h, int stride, const fd_result* r, float margin) {
    if (!bgr || w <= 0 || w > 16384 || h <= 0 || h > 16384 || stride < 3 * w)
        return FD_INVALID;
    auto black = [&](int x, int y, int right, int bottom) {
        for (; y < bottom; ++y)
            std::memset(bgr + ptrdiff_t(y) * stride + x * 3, 0, (right - x) * 3);
    };
    if (!r || r->width != w || r->height != h || r->count < 0 || r->count > FD_CAPACITY ||
        r->available != r->count || r->flags & (FD_OVERFLOW | FD_PARTIAL_SCAN | FD_INVALID_RESULT) ||
        !(margin >= 0 && margin <= 2)) {
        black(0, 0, w, h);
        return FD_INVALID;
    }
    for (int i = 0; i < r->count; ++i) {
        const auto& f = r->faces[i];
        if (!(f.x >= 0 && f.y >= 0 && f.width > 0 && f.height > 0 && f.x < w && f.y < h &&
              f.width <= w + 1 && f.height <= h + 1)) {
            black(0, 0, w, h);
            return FD_INVALID;
        }
        float m = margin + (f.source == FD_PREDICTED ? 0.15f : 0.f);
        black(std::max(0, int(std::floor(f.x - m * f.width))),
              std::max(0, int(std::floor(f.y - m * f.height))),
              std::min(w, int(std::ceil(f.x + (1 + m) * f.width))),
              std::min(h, int(std::ceil(f.y + (1 + m) * f.height))));
    }
    return FD_OK;
}
}
