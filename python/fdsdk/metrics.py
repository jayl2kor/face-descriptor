"""Evaluation on raw image coordinates. Ground truth uses xywh and per-scene IDs."""

from collections import Counter, defaultdict
import math

import numpy as np


def ratio(n, d):
    return n / d if d else None


def iou(a, b):
    x, y, w, h = a
    u, v, s, t = b
    intersection = max(0, min(x + w, u + s) - max(x, u)) * max(
        0, min(y + h, v + t) - max(y, v)
    )
    return intersection / (w * h + s * t - intersection) if intersection else 0.0


def match(truth, predictions, threshold=0.5):
    """Highest-score first, one ground-truth ID per detection."""
    remaining = dict(truth)
    matches = {}
    for prediction in sorted(predictions, key=lambda f: -f.score):
        if not remaining:
            break
        best = max(sorted(remaining), key=lambda k: iou(remaining[k], prediction.xywh))
        if iou(remaining[best], prediction.xywh) >= threshold:
            matches[best] = prediction
            del remaining[best]
    return matches


def scores(tp, gt, predicted, frames):
    return dict(
        tp=tp,
        gt=gt,
        fp=predicted - tp,
        fn=gt - tp,
        recall=ratio(tp, gt),
        precision=ratio(tp, predicted),
        f1=ratio(2 * tp, predicted + gt),
        fppi=ratio(predicted - tp, frames),
    )


def coverage(mask, box):
    x, y, w, h = box
    region = mask[
        max(0, math.floor(y)) : math.ceil(y + h),
        max(0, math.floor(x)) : math.ceil(x + w),
    ]
    if not region.size:
        raise ValueError("Empty ground-truth region")
    return np.count_nonzero(region == 0) / region.size


def evaluate_video(frames):
    """Input tuples (scene, duration_ms, gt, list of faces, binary mask, blackout).
    Ground truth contains only visible objects. A zero in mask means redacted.
    """
    counts = Counter()
    tracks = defaultdict(Counter)
    last_id = {}
    last_error = {}
    visible = set()
    streaks = defaultdict(float)
    maxima = Counter()
    delays = {"first": [], "reentry": []}
    unseen = []
    pending = {}
    jitter = []
    for scene, duration, gt, faces, mask, blackout in frames:
        ids = {(scene, k) for k in gt}
        for old in visible - ids:
            if old in pending:
                unseen.append(pending.pop(old)[1])
            last_error.pop(old, None)
            for key in ("miss_ms", "exposed_ms", "miss_frames", "exposed_frames"):
                streaks.pop((old, key), None)
        counts["frames"] += 1
        counts["blackouts"] += int(blackout)
        counts["face_frames"] += len(gt)
        counts["visible_frames"] += bool(gt)
        counts["detections"] += len(faces)
        matched = match(gt, faces)
        observed = match(gt, [f for f in faces if f.source != 2])
        counts["observed"] += len(observed)
        counts["tp"] += len(matched)
        counts["complete_frames"] += bool(gt) and len(matched) == len(gt)
        any_exposed = False
        for k, box in gt.items():
            uid = (scene, k)
            if uid not in visible:
                pending[uid] = ["reentry" if uid in tracks else "first", 0.0]
            tracks[uid]["visible"] += 1
            if uid in pending:
                if k in observed:
                    kind, delay = pending.pop(uid)
                    delays[kind].append(delay)
                else:
                    pending[uid][1] += duration
            if k in matched:
                tracks[uid]["hit"] += 1
                f = matched[k]
                if f.id and uid in last_id and last_id[uid] != f.id:
                    counts["switches" if uid in visible else "reentry_switches"] += 1
                if f.id:
                    last_id[uid] = f.id
                x, y, w, h = box
                error = (
                    f.x + f.width * 0.5 - x - w * 0.5,
                    f.y + f.height * 0.5 - y - h * 0.5,
                )
                if uid in last_error:
                    jitter.append(math.dist(error, last_error[uid]) / math.hypot(w, h))
                last_error[uid] = error
            else:
                last_error.pop(uid, None)
            c = coverage(mask, box)
            counts["coverage_sum"] += c
            counts["fully_uncovered"] += c == 0
            for percent in (90, 95, 99):
                counts["exposed_" + str(percent)] += c < percent / 100
            any_exposed |= c < 0.95
            for key, hit in [("miss", k not in matched), ("exposed", c < 0.95)]:
                for suffix, step in [("_ms", duration), ("_frames", 1)]:
                    metric = key + suffix
                    streaks[uid, metric] = streaks[uid, metric] + step if hit else 0
                    maxima[metric] = max(maxima[metric], streaks[uid, metric])
        counts["frames_exposed"] += any_exposed
        visible = ids
    unseen.extend(p[1] for p in pending.values())
    n = counts["face_frames"]
    result = scores(counts["tp"], n, counts["detections"], counts["frames"])
    result.update(
        observed_recall=ratio(counts["observed"], n),
        frames=counts["frames"],
        all_faces_recall=ratio(counts["complete_frames"], counts["visible_frames"]),
        tracks=len(tracks),
        tracks_found=sum(t["hit"] > 0 for t in tracks.values()),
        mean_track_recall=ratio(
            sum(t["hit"] / t["visible"] for t in tracks.values()), len(tracks)
        ),
        mean_coverage=ratio(counts["coverage_sum"], n),
        longest=dict(maxima),
        delays_ms=delays,
        never_detected_lower_bound_ms=unseen,
        jitter_p50_p95=np.percentile(jitter, [50, 95]).tolist() if jitter else None,
    )
    for key in (
        "switches",
        "reentry_switches",
        "blackouts",
        "fully_uncovered",
        "frames_exposed",
        "exposed_90",
        "exposed_95",
        "exposed_99",
    ):
        result[key] = counts[key]
    return result
