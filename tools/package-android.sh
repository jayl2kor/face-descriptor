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
cp tools/bench-portrait.sh "$stage/$name/"
cp docs/android-106.md "$stage/$name/README.md"
cp "$ANDROID_NDK_HOME/NOTICE.toolchain" "$stage/$name/"
cp "$ANDROID_NDK_HOME/NOTICE" "$stage/$name/NOTICE.ndk"
PYTHONPATH=python:tools OPENBLAS_NUM_THREADS=1 "${PYTHON:-python3}" - "$stage/$name/input.nv12" <<'PY'
from pathlib import Path
import sys
from cpu_quota import make_stream
make_stream(Path(sys.argv[1]))
PY
# Same face and motion at each camera resolution. Crop before scaling so
# the downsampled fixture still has the 9:16 field of view of the 720p clip.
for width in 360 720 1080; do
    height=$((width * 16 / 9))
    ffmpeg -nostdin -v error -f rawvideo -pixel_format nv12 -video_size 3840x2160 \
        -i "$stage/$name/input.nv12" -vf "crop=720:1280:24:0,scale=$width:$height" \
        -c:v rawvideo -pix_fmt nv12 -f rawvideo "$stage/$name/input-$width.nv12"
    test "$(wc -c < "$stage/$name/input-$width.nv12")" -eq "$((width * height * 6))"
    # Two different people in the same NASA photograph. Move the window
    # horizontally so the detector and both landmark calls see fresh pixels.
    ffmpeg -nostdin -v error -filter_threads 1 -loop 1 -i tests/data/duo.jpg \
        -vf "crop=720:1280:10+8*abs(n-2):32,scale=$width:$height" -frames:v 4 \
        -c:v rawvideo -pix_fmt nv12 -f rawvideo "$stage/$name/duo-$width.nv12"
    test "$(wc -c < "$stage/$name/duo-$width.nv12")" -eq "$((width * height * 6))"
done
(cd "$stage" && zip -q -r "$name.zip" "$name")
mv "$stage/$name.zip" dist/
(cd dist && sha256sum "$name.zip" > "$name.zip.sha256")
