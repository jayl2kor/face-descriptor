"""Bundle the source, measurements and optional Linux binaries. No runtime downloads."""

import argparse
import hashlib
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
VERSION = "fdsdk-0.1.0"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--linux",
        action="store_true",
        help="Add both CMake-installed Linux variants from dist/",
    )
    options = parser.parse_args()
    folder = ROOT / "dist"
    folder.mkdir(exist_ok=True)
    name = VERSION + ("-linux-x86_64" if options.linux else "-source")
    destination = folder / (name + ".tar.gz")
    inputs = [
        ".clang-format",
        ".gitignore",
        "CMakeLists.txt",
        "README.md",
        "instruction.md",
        "requirements.txt",
        "src",
        "include",
        "examples",
        "models",
        "tests",
        "python",
        "tools",
        "docs",
        "research",
        "benchmarks",
    ]
    if options.linux:
        for target in ("linux-x86_64", "linux-avx2"):
            inputs.extend(
                [f"dist/{target}/bin/fd_bench", f"dist/{target}/lib/libfdsdk.so"]
            )
    with tarfile.open(destination, "w:gz", compresslevel=9) as archive:
        for entry in inputs:
            source = ROOT / entry
            files = sorted(source.rglob("*")) if source.is_dir() else [source]
            for path in files:
                if (
                    "__pycache__" in path.parts
                    or path.suffix == ".pyc"
                    or path.is_dir()
                ):
                    continue
                if not path.is_file() or path.is_symlink():
                    raise ValueError(f"Expected a regular file at {path}")
                archive.add(
                    path, arcname=Path(name) / path.relative_to(ROOT), recursive=False
                )
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    destination.with_suffix(".gz.sha256").write_text(
        digest + "  " + destination.name + "\n"
    )
    print(destination, destination.stat().st_size, digest)


if __name__ == "__main__":
    main()
