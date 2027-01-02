"""Count executed instructions in the Android SDK's .text under QEMU user mode.

The four-frame replay validates face and landmark counts. Results exclude the
loader, libc, the test driver and other shared objects. They do not measure time.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def text_range(library, base):
    dump = subprocess.check_output(["readelf", "-WS", library], text=True)
    section = next(line.split() for line in dump.splitlines() if " .text " in line)
    k = section.index(".text")
    start = base + int(section[k + 2], 16)
    return start, start + int(section[k + 4], 16)


def count(trace, bounds, markers):
    # Each AArch64 instruction takes one 32-bit word. Use guest start addresses
    # and instruction lines so the disassembler need not understand FP16.
    low, high = bounds
    detect, landmarks, stop = markers
    size = {}
    stage = None
    counts = []
    block = None
    with trace.open("rb") as data:
        for line in data:
            if line.startswith(b"Trace "):
                pc = int(line.split(b"/", 2)[1], 16)
                if pc == detect:
                    if stage is not None:
                        raise ValueError("Missing frame delimiter")
                    stage = 0
                    counts.append([Counter(), Counter()])
                elif pc == landmarks:
                    if stage != 0:
                        raise ValueError("Expected a preceding detection")
                    stage = 1
                elif pc == stop:
                    if stage != 1:
                        raise ValueError("Expected preceding landmarks")
                    stage = None
                if stage is not None and low <= pc < high:
                    counts[-1][stage][pc] += 1
            elif line.startswith(b"IN:"):
                block = None
            elif line.startswith(b"0x"):
                if block is None:
                    block = int(line.split(b":", 1)[0], 16)
                    size[block] = 0
                size[block] += 1
    if (
        stage is not None
        or len(counts) != 4
        or any(not part for row in counts for part in row)
    ):
        raise ValueError("Expected four complete detections and landmark batches")
    return [
        [sum(size[pc] * n for pc, n in part.items()) for part in row] for row in counts
    ]


def replay(args, cpu, people, sample, library, detector, mesh):
    ld_path = f"{library.parent.resolve()}:{args.sysroot.resolve()}/system/lib64"
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "blocks.log"
        command = [
            args.qemu,
            "-cpu",
            cpu,
            "-L",
            args.sysroot,
            "-E",
            "LD_LIBRARY_PATH=" + ld_path,
            "-d",
            "in_asm,exec,nochain",
            "-D",
            trace,
            args.driver,
            detector,
            mesh,
            sample,
            str(args.width),
            str(people),
        ]
        output = subprocess.check_output(command, text=True).splitlines()
        marker = output[0].split()
        if marker[0] != "markers" or len(marker) != 5 or len(output) != 5:
            raise ValueError("Unexpected replay output")
        base, *markers = [int(pc, 16) for pc in marker[1:]]
        counts = count(trace, text_range(library, base), markers)
    frames = []
    for line, (det, lm) in zip(output[1:], counts, strict=True):
        k, w, h, calls, mem = map(int, line.split()[1:])
        frames.append(
            dict(
                frame=k,
                network=[w, h],
                calls=calls,
                sdk_bytes=mem,
                detector=det,
                landmarks=lm,
                total=det + lm,
            )
        )
    return dict(cpu=cpu, people=people, input_sha256=digest(sample), frames=frames)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("qemu", type=Path)
    p.add_argument("sysroot", type=Path, help="Android linker and system/lib64")
    p.add_argument("driver", type=Path, help="trace_106.cpp compiled for Android ARM64")
    p.add_argument(
        "inputs", type=Path, help="Extracted directory with input-*.nv12 and duo-*.nv12"
    )
    for name in ("previous", "current"):
        p.add_argument(
            "--" + name,
            nargs=3,
            required=True,
            type=Path,
            metavar=("LIB", "DETECTOR", "MESH"),
        )
    p.add_argument("--width", type=int, choices=[360, 720, 1080], default=720)
    args = p.parse_args()
    version = subprocess.check_output([args.qemu, "--version"], text=True).splitlines()[
        0
    ]
    result = dict(
        input=f"{args.width}x{args.width * 16 // 9} NV12",
        preset=96,
        workers=1,
        hold_frames=0,
        qemu=version,
        measurement="Executed AArch64 instructions in libfdsdk.so .text, excluding system libraries. Not cycles or latency.",
    )
    for name in ("previous", "current"):
        lib, det, mesh = getattr(args, name)
        if lib.name != "libfdsdk.so":
            raise ValueError("Expected a libfdsdk.so")
        cases = []
        for cpu in ("max", "cortex-a53"):
            for people, stem in ((1, "input"), (2, "duo")):
                path = args.inputs / f"{stem}-{args.width}.nv12"
                cases.append(replay(args, cpu, people, path, lib, det, mesh))
        result[name] = dict(
            library_sha256=digest(lib),
            detector_sha256=digest(det),
            model_sha256=digest(mesh),
            cases=cases,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
