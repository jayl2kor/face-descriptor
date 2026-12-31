#!/usr/bin/env bash
# Bundle the same native binaries installed by build-mobile.sh, plus the replay fixture.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${ANDROID_NDK_HOME:?set ANDROID_NDK_HOME}"
tools/build-mobile.sh android
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
name=fdsdk-android-arm64-106
mkdir -p "$stage/$name/examples"
cp -R dist/android/{bin,lib,include,share} "$stage/$name/"
cp examples/filter106.cpp "$stage/$name/examples/"
cp docs/android-106.md "$stage/$name/README.md"
cp "$ANDROID_NDK_HOME/NOTICE.toolchain" "$stage/$name/"
cp "$ANDROID_NDK_HOME/NOTICE" "$stage/$name/NOTICE.ndk"
PYTHONPATH=python:tools OPENBLAS_NUM_THREADS=1 "${PYTHON:-python3}" - "$stage/$name/input.nv12" <<'PY'
from pathlib import Path
import sys
from cpu_quota import make_stream
make_stream(Path(sys.argv[1]))
PY
(cd "$stage" && zip -q -r "$name.zip" "$name")
mv "$stage/$name.zip" dist/
(cd dist && sha256sum "$name.zip" > "$name.zip.sha256")
