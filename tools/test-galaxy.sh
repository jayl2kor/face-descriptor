#!/usr/bin/env bash
# Check shipped contents, then run Java/JNI integration tests on a Linux build.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${ANDROID_HOME:?set ANDROID_HOME}"
bt="$ANDROID_HOME/build-tools/35.0.0"
platform="$ANDROID_HOME/platforms/android-35/android.jar"
jdk="${JAVA_HOME:-$(dirname "$(dirname "$(readlink -f "$(command -v javac)")")")}"
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
(cd dist && sha256sum -c SHA256SUMS.txt)
apk=dist/fdsdk-galaxy-arm64.apk
"$bt/apksigner" verify "$apk"
"$bt/zipalign" -c -P 16 4 "$apk"
"$bt/aapt2" dump badging "$apk" > "$stage/manifest"
grep -Fx "native-code: 'arm64-v8a'" "$stage/manifest"
grep -E "^(minSdkVersion|sdkVersion):'24'" "$stage/manifest"
if grep -q '^uses-permission' "$stage/manifest"; then
    echo 'Unexpected permission in APK' >&2
    exit 1
fi
unzip -q dist/fdsdk-android-arm64.aar -d "$stage/aar"
unzip -q "$apk" -d "$stage/apk"
for lib in libfdsdk.so libfdsdk_jni.so; do
    cmp "$stage/aar/jni/arm64-v8a/$lib" "$stage/apk/lib/arm64-v8a/$lib"
done
for model in yunet.fd mesh.fd mesh-192.fd; do
    cmp "models/$model" "$stage/aar/assets/fdsdk/$model"
    cmp "models/$model" "$stage/apk/assets/fdsdk/$model"
done
unzip -p dist/fdsdk-android-arm64-106.zip fdsdk-android-arm64-106/input.nv12 \
    | cmp - "$stage/apk/assets/input.nv12"

cmake -S . -B build-android-host -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DBUILD_TESTING=OFF -DFD_TOOLS=OFF
cmake --build build-android-host --parallel 4
bridge() {
    local out="$1"
    shift
    "${CXX:-c++}" -std=c++17 -O2 -shared -fPIC -Iinclude -Itools -I"$jdk/include" \
        -I"$jdk/include/linux" "$@" -Lbuild-android-host -lfdsdk -pthread -o "$stage/$out"
}
bridge libfdsdk_jni.so android/library/face_jni.cpp
bridge libfdsdk_replay.so -DFD_REPLAY_LIBRARY android/demo/replay_jni.cpp tools/live_bench.cpp
classpath="$stage/aar/classes.jar:$stage:$platform"
javac --release 8 -encoding UTF-8 -cp "$classpath" -d "$stage" android/demo/Replay.java android/tests/Smoke.java
LD_LIBRARY_PATH="$PWD/build-android-host" java -Xcheck:jni -Djava.library.path="$stage" \
    -cp "$classpath" org.fdsdk.Smoke "$stage/aar/assets/fdsdk" "$stage/apk/assets/input.nv12" "$stage/result.json"
"${PYTHON:-python3}" - "$stage/result.json" <<'PY'
import json
import sys
from pathlib import Path
for suffix, side in (("", 256), ("-192", 192)):
    d = json.loads(Path(sys.argv[1] + suffix).read_text())
    assert d["landmark_input"] == side
    assert d["edge"] == 480 and d["workers"] == 2 and d["paired_workspace"]
    assert d["slots"] == d["all_106_frames"] == 2 and d["mesh_ok"] == 20
    assert 0 < d["sdk_bytes"] <= 4_000_000
print("4K replay with 10 x 106 points per frame OK")
for w in (360, 720, 1080):
    for edge, short in ((224, 128), (320, 192), (480, 288)):
        for model, side in (("STANDARD_256", 256), ("FAST_192", 192)):
            r = json.loads(Path(f"{sys.argv[1]}-{w}-{edge}-{model}").read_text())
            assert r["landmark_input"] == side
            assert (r["width"], r["height"], r["network"]) == (w, w * 16 // 9, [short, edge])
            assert r["workers"] == 2 and r["paired_workspace"] and r["process_every_frame"]
            assert r["slots"] == r["all_106_frames"] == r["mesh_ok"] == 4
            assert r["predicted_frames"] == r["skipped"] == 0
            assert 0 < r["sdk_bytes"] <= 4_000_000
print("Portrait replays at 360p/720p/1080p x 224/320/480 x two landmark models OK")
PY
