#!/usr/bin/env bash
# Assemble a self-contained Xcode source project without redistributing an Apple SDK.
set -euo pipefail
cd "$(dirname "$0")/.."
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
name=fdsdk-ios-arm64-106
root="$stage/$name"
mkdir -p "$root"/{tools,examples} dist
cp -R CMakeLists.txt include src models "$root/"
cp -R tools/ios tools/live_bench.cpp tools/live_bench.h tools/build-mobile.sh tools/bench.cpp tools/memory_106.cpp "$root/tools/"
cp examples/filter106.cpp "$root/examples/"
cp docs/ios-106.md "$root/README.md"
PYTHONPATH=python:tools OPENBLAS_NUM_THREADS=1 "${PYTHON:-python3}" - "$root/input.nv12" <<'PY'
from pathlib import Path
import sys
from cpu_quota import make_stream
make_stream(Path(sys.argv[1]))
PY
(cd "$stage" && zip -q -r "$name.zip" "$name")
mv "$stage/$name.zip" dist/
(cd dist && sha256sum "$name.zip" > "$name.zip.sha256")
