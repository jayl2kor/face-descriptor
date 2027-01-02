"""Check real interview clips and optionally time native playback.

The sources, decoding commands and expected placement are in docs/25-compact-106.md.
The broad windows only check subject coverage. They are not landmark ground truth.
"""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from bench_recall import compare
from benchmark import digest
from fdsdk import ROOT, Detector, Mesh


# Center windows in source pixels. Interviewees do not cross.
WINDOWS = {
    "1": [(810, 120, 1080, 420)],
    "2": [(710, 220, 900, 530), (1070, 220, 1270, 530)],
    "3check": [(470, 80, 1180, 480)],
    "4check": [(680, 200, 940, 570), (950, 200, 1240, 570)],
}
CROPS = {
    "portrait": (656, 0, 608, 1080),
    "landscape": (0, 0, 1920, 1080),
    "landscape_zoom": (480, 96, 960, 540),
}


def resize(frame, crop, w, h):
    x, y, width, height = crop
    luma = frame[y : y + height, x : x + width]
    top = len(frame) * 2 // 3 + y // 2
    uv = frame[top : top + height // 2, x : x + width].reshape(
        height // 2, width // 2, 2
    )
    return cv2.resize(luma, (w, h)), cv2.resize(uv, (w // 2, h // 2))


class Coverage:
    def __init__(self, stack, folder, model, clip):
        os.environ["FDSDK_LIB"] = str((folder / "libfdsdk.so").resolve())
        self.detector = stack.enter_context(
            Detector("fast", input_long=96, hold_frames=0)
        )
        self.mesh = stack.enter_context(Mesh(model, workers=1, detector=self.detector))
        self.windows = WINDOWS[clip]
        self.ids = []
        self.missed = 0
        self.stats = dict(
            complete=0,
            extra=0,
            full_frames=0,
            reduced_scan_frames=0,
            extra_pass_frames=0,
            id_change_frames=0,
            max_incomplete_run=0,
        )

    def observe(self, image, ts, crop):
        x, y, cw, ch = crop
        h, w = image[0].shape
        result = self.detector.detect(image, ts, "nv12")
        faces = list(result)
        points = self.mesh.predict_batch(image, faces, 106, "nv12")
        stats = self.stats
        stats["reduced_scan_frames"] += (
            max(result.times.model_height, result.times.model_width) == 80
        )
        stats["extra_pass_frames"] += result.times.calls > 1
        hit = [None] * len(self.windows)
        seen = set()
        extra = 0
        for f, p in zip(faces, points, strict=True):
            if f.source == 2 or f.last_detection_us != ts:
                raise ValueError("Expected a current-frame detection")
            u = x + (f.x + f.width / 2) * cw / w
            v = y + (f.y + f.height / 2) * ch / h
            for j, (left, top, right, bottom) in enumerate(self.windows):
                if left <= u <= right and top <= v <= bottom:
                    extra += j in seen
                    seen.add(j)
                    if p.count == 106 and np.isfinite(p.xy).all():
                        hit[j] = f.id
                    break
            else:
                extra += 1
        count = sum(k is not None for k in hit)
        stats["complete"] += count
        stats["extra"] += extra
        stats["full_frames"] += int(count == len(hit) and extra == 0)
        if count == len(hit):
            stats["id_change_frames"] += int(bool(self.ids) and self.ids != hit)
            self.ids = hit
            self.missed = 0
        else:
            self.missed += 1
            stats["max_incomplete_run"] = max(stats["max_incomplete_run"], self.missed)


def source(inputs, clip):
    shape = (150, 1080, 1280) if clip == "3check" else (600, 1620, 1920)
    return np.memmap(inputs / f"{clip}.nv12", np.uint8, "r").reshape(shape)


def layout(clip, case, plane):
    crop = (0, 0, 1280, 720) if clip == "3check" else CROPS[case]
    w, h = plane, plane * 16 // 9
    if case != "portrait":
        w, h = h, w
    return crop, w, h


def verify(args, clip, case, plane, out, tmp):
    people = len(WINDOWS[clip])
    raw = source(args.inputs, clip)
    crop, w, h = layout(clip, case, plane)
    result = dict(case=case, width=w, height=h, people=people, frames=len(raw))
    with ExitStack() as stack:
        pipes = (
            Coverage(stack, args.previous, args.previous_model, clip),
            Coverage(stack, args.current, args.current_model, clip),
        )
        result["previous"], result["current"] = [pipe.stats for pipe in pipes]
        # Five-second native runs fit the replay driver's 512 MiB input limit
        # even at 1080p. Face coverage above is evaluated without any resets.
        for segment in range(len(raw) // 150):
            path = tmp / "segment.nv12"
            with path.open("wb") as stream:
                for i in range(segment * 150, (segment + 1) * 150):
                    image = resize(raw[i], crop, w, h)
                    if out:
                        for channel in image:
                            channel.tofile(stream)
                    for pipe in pipes:
                        pipe.observe(image, i * 33333, crop)
            if out:
                compare(
                    args,
                    out,
                    path,
                    w,
                    people,
                    "nv12",
                    96,
                    150,
                    0,
                    segment,
                    height=h,
                    case=case,
                    segment=segment,
                )
    return result


def run(args):
    clips = {}
    sources = ("3check", "4check") if args.additional else ("1", "2")
    for clip in sources:
        s = sha256()
        with (args.inputs / f"{clip}.nv12").open("rb") as stream:
            while chunk := stream.read(1 << 20):
                s.update(chunk)
        clips[clip] = s.hexdigest()
    with ExitStack() as stack:
        tmp = Path(stack.enter_context(TemporaryDirectory()))
        out = stack.enter_context(args.timings.open("w")) if args.timings else None
        rows = [
            verify(args, clip, case, plane, out, tmp)
            for case in CROPS
            for plane in ([360, 720, 1080] if case == "portrait" else [720])
            for clip in sources
            if clip != "3check" or case == "landscape"
        ]
    return dict(
        source_nv12_sha256=clips,
        library_sha256=[
            digest(lib / "libfdsdk.so") for lib in (args.previous, args.current)
        ],
        models=[digest(model) for model in (args.previous_model, args.current_model)],
        results=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path)
    p.add_argument("previous_model", type=Path)
    p.add_argument("inputs", type=Path)
    p.add_argument("--current", type=Path, default=ROOT / "build-clang")
    p.add_argument("--current-model", type=Path, default=ROOT / "models/mesh-64.fd")
    p.add_argument("--timings", type=Path)
    p.add_argument(
        "--additional", action="store_true", help="Use the second pair of clips"
    )
    cv2.setNumThreads(1)
    print(json.dumps(run(p.parse_args()), indent=2))
