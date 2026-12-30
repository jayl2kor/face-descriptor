"""Local file demo. Results go to stdout unless a masked output alone was requested."""

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import sys

import cv2

from . import Detector, Mesh, MODES


def run(args):
    if not args.input.is_file():
        raise ValueError("Input must be a local file")
    for path in (args.jsonl, args.redact):
        if path and (path.exists() or path.is_symlink()):
            raise ValueError(f"Refusing to replace {path}")
    if args.jsonl and args.redact and args.jsonl.resolve() == args.redact.resolve():
        raise ValueError("Choose different filenames for JSON and redacted output")
    if not (0 <= args.min_observed <= 64 and 0 <= args.margin <= 2):
        raise ValueError("Expected min-observed 0..64 and margin 0..2")
    settings = {
        k: v
        for k, v in vars(args).items()
        if k
        in (
            "score",
            "max_faces",
            "min_face",
            "refine_interval",
            "input_long",
            "tile_size",
        )
        and v is not None
    }
    with ExitStack() as stack:
        detector = stack.enter_context(Detector(args.mode, **settings))
        mesh = stack.enter_context(Mesh()) if args.landmarks else None
        log = (
            stack.enter_context(args.jsonl.open("x"))
            if args.jsonl
            else (None if args.redact else sys.stdout)
        )
        blackouts = 0
        frames = 0

        def process(frame, ts):
            nonlocal blackouts, frames
            result = detector.detect(frame, ts, rotation=args.rotation)
            record = result.as_dict()
            record.update(frame=frames, width=result.width, height=result.height)
            if mesh:
                for face, entry in zip(result, record["faces"]):
                    if face.source != 2:
                        entry["landmarks"] = mesh.predict(
                            frame, face, args.landmarks, rotation=args.rotation
                        ).as_dict()
            if args.redact:
                observed = sum(f.source != 2 for f in result)
                blocked = observed < args.min_observed or not detector.redact(
                    frame, result, args.margin
                )
                if blocked:
                    frame.fill(0)
                    blackouts += 1
                record["blackout"] = blocked
            if log:
                print(
                    json.dumps(record, separators=(",", ":"), allow_nan=False), file=log
                )
            frames += 1

        if args.input.suffix.lower() in (
            ".png",
            ".bmp",
            ".webp",
            ".jpg",
            ".jpeg",
            ".tif",
            ".tiff",
        ):
            frame = cv2.imread(
                str(args.input), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
            )
            if frame is None:
                raise ValueError("Cannot read image")
            process(frame, None)
            if args.redact:
                if args.redact.suffix.lower() != ".png":
                    raise ValueError("Use a .png output for images")
                ok, png = cv2.imencode(".png", frame)
                if not ok:
                    raise OSError("Could not encode the image")
                with args.redact.open("xb") as out:
                    out.write(png)
        else:
            capture = cv2.VideoCapture(str(args.input))
            stack.callback(capture.release)
            capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
                raise ValueError("Cannot read video with a valid frame rate")
            writer = None
            last = -1
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                h, w = frame.shape[:2]
                pts = capture.get(cv2.CAP_PROP_POS_MSEC) * 1000
                ts = (
                    round(pts)
                    if math.isfinite(pts) and pts > last
                    else max(last + 1, round(frames * 1e6 / fps))
                )
                last = ts
                process(frame, ts)
                if args.redact:
                    if writer is None:
                        if args.redact.suffix.lower() != ".mp4" or w % 2 or h % 2:
                            raise ValueError("Use .mp4 with even image dimensions")
                        size = (w, h)
                        writer = cv2.VideoWriter(
                            str(args.redact), cv2.VideoWriter_fourcc(*"mp4v"), fps, size
                        )
                        stack.callback(writer.release)
                        if not writer.isOpened():
                            raise OSError("Cannot open MP4 encoder")
                    if (w, h) != size:
                        raise ValueError("Unexpected change in video dimensions")
                    writer.write(frame)
            if not frames:
                raise ValueError("No decodable video frames")
        print(
            json.dumps(
                dict(
                    frames=frames,
                    blackouts=blackouts,
                    backend=detector.backend,
                    engine_bytes=detector.memory,
                    mesh_bytes=mesh.memory if mesh else 0,
                )
            ),
            file=sys.stderr,
        )


def main():
    parser = argparse.ArgumentParser(
        description="Detect faces in a local image or video. Masking may miss faces."
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("--mode", choices=MODES, default="balanced")
    parser.add_argument("--rotation", type=int, choices=(0, 90, 180, 270), default=0)
    parser.add_argument("--landmarks", type=int, choices=(106, 240, 280))
    parser.add_argument("--score", type=float)
    parser.add_argument("--max-faces", type=int)
    parser.add_argument("--min-face", type=float)
    parser.add_argument("--input-long", type=int)
    parser.add_argument("--refine-interval", type=int)
    parser.add_argument("--tile-size", type=int)
    parser.add_argument("--jsonl", type=Path)
    parser.add_argument(
        "--redact", type=Path, help="Write a black-masked PNG or silent MP4"
    )
    parser.add_argument("--margin", type=float, default=0.35)
    parser.add_argument(
        "--min-observed",
        type=int,
        default=1,
        help="Black out the whole frame below this observed count",
    )
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, OSError, cv2.error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
