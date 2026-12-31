#!/usr/bin/env bash
# Build the AAR, then consume its Java classes, native libraries and assets in the APK.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${ANDROID_HOME:?set ANDROID_HOME}" "${ANDROID_NDK_HOME:?set ANDROID_NDK_HOME}"
bt="$ANDROID_HOME/build-tools/35.0.0"
platform="$ANDROID_HOME/platforms/android-35/android.jar"
llvm="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin"
cxx="$llvm/aarch64-linux-android24-clang++"
test -x "$bt/aapt2" && test -x "$cxx" && test -r "$platform" || {
    echo "Install Android SDK Platform 35, Build Tools 35.0.0 and Linux NDK r28c" >&2
    exit 1
}
tools/package-android.sh
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
aar="$stage/library"
app="$stage/demo"
abi=arm64-v8a
mkdir -p "$aar/jni/$abi" "$aar/assets/fdsdk" "$stage/classes" "$stage/demo-classes" "$app/lib/$abi"
cp android/library/AndroidManifest.xml "$aar/"
touch "$aar/R.txt"
echo '-keep class org.fdsdk.Face106 { *; }' > "$aar/proguard.txt"
cp dist/android/share/fdsdk/* "$aar/assets/fdsdk/"
cp "$ANDROID_NDK_HOME/NOTICE.toolchain" "$aar/assets/fdsdk/"
cp "$ANDROID_NDK_HOME/NOTICE" "$aar/assets/fdsdk/NOTICE.ndk"
"$llvm/llvm-strip" --strip-unneeded -o "$aar/jni/$abi/libfdsdk.so" dist/android/lib/libfdsdk.so
build_bridge() {
    local out="$1"
    shift
    "$cxx" -std=c++17 -O3 -DNDEBUG -fPIC -fvisibility=hidden -Wall -Wextra -shared \
        -static-libstdc++ -Iinclude -Itools "$@" -Ldist/android/lib -lfdsdk -Wl,-z,defs \
        -Wl,-z,max-page-size=16384 -Wl,-soname,"$(basename "$out")" \
        -Wl,--exclude-libs,ALL -Wl,--strip-all -o "$out"
}
build_bridge "$aar/jni/$abi/libfdsdk_jni.so" android/library/face_jni.cpp
javac --release 8 -encoding UTF-8 -classpath "$platform" -d "$stage/classes" android/library/Face106.java
jar cf "$aar/classes.jar" -C "$stage/classes" .
(cd "$aar" && zip -qr "$stage/fdsdk-android-arm64.aar" .)

cp -R "$aar/assets" "$app/"
cp "$aar/jni/$abi/"*.so "$app/lib/$abi/"
cp tests/data/astronaut.png "$app/assets/"
unzip -p dist/fdsdk-android-arm64-106.zip fdsdk-android-arm64-106/input.nv12 > "$app/assets/input.nv12"
test "$(wc -c < "$app/assets/input.nv12")" -eq 49766400
for width in 360 720 1080; do
    unzip -p dist/fdsdk-android-arm64-106.zip "fdsdk-android-arm64-106/input-$width.nv12" \
        > "$app/assets/input-$width.nv12"
    unzip -p dist/fdsdk-android-arm64-106.zip "fdsdk-android-arm64-106/duo-$width.nv12" \
        > "$app/assets/duo-$width.nv12"
done
build_bridge "$app/lib/$abi/libfdsdk_replay.so" -DFD_REPLAY_LIBRARY \
    tools/live_bench.cpp android/demo/replay_jni.cpp
javac --release 8 -encoding UTF-8 -classpath "$platform:$aar/classes.jar" \
    -d "$stage/demo-classes" android/demo/*.java
jar cf "$stage/demo.jar" -C "$stage/demo-classes" .
"$bt/d8" --lib "$platform" --min-api 24 --release --output "$app" "$aar/classes.jar" "$stage/demo.jar"
"$bt/aapt2" compile --dir android/demo/res -o "$stage/res.zip"
"$bt/aapt2" link -I "$platform" --manifest android/demo/AndroidManifest.xml \
    -A "$app/assets" -o "$app/unsigned.apk" "$stage/res.zip"
(cd "$app" && zip -q -0 unsigned.apk classes.dex lib/"$abi"/*.so)
"$bt/zipalign" -P 16 -f 4 "$app/unsigned.apk" "$app/aligned.apk"

# Each checkout uses a private test-only certificate unless a signing identity is supplied.
if [[ -z "${FD_KEYSTORE:-}" ]]; then
    keys="$PWD/.cache/galaxy/signing"
    mkdir -p -m 700 "$keys"
    FD_KEYSTORE="$keys/test.p12"
    FD_KEY_ALIAS=fdsdk
    if [[ ! -f "$FD_KEYSTORE" ]]; then
        (umask 077; openssl rand -hex 24 > "$keys/password")
        export FD_STORE_PASS="$(cat "$keys/password")"
        (umask 077; keytool -genkeypair -keystore "$FD_KEYSTORE" -storetype PKCS12 \
            -storepass:env FD_STORE_PASS -keypass:env FD_STORE_PASS -alias "$FD_KEY_ALIAS" \
            -keyalg RSA -keysize 3072 -validity 3650 -dname "CN=FDSDK Android Test")
    fi
    export FD_STORE_PASS="$(cat "$keys/password")"
    export FD_KEY_PASS="$FD_STORE_PASS"
fi
: "${FD_STORE_PASS:?set FD_STORE_PASS}" "${FD_KEY_ALIAS:?set FD_KEY_ALIAS}"
export FD_KEY_PASS="${FD_KEY_PASS:-$FD_STORE_PASS}"
apk="$stage/fdsdk-galaxy-arm64.apk"
"$bt/apksigner" sign --ks "$FD_KEYSTORE" --ks-key-alias "$FD_KEY_ALIAS" \
    --ks-pass env:FD_STORE_PASS --key-pass env:FD_KEY_PASS --v4-signing-enabled false \
    --out "$apk" "$app/aligned.apk"
"$bt/apksigner" verify --verbose --print-certs "$apk"
"$bt/zipalign" -c -P 16 4 "$apk"
for lib in "$app/lib/$abi/"*.so; do
    "$llvm/llvm-readelf" -lW "$lib" | awk '
        $1 == "LOAD" { n++; if ($NF != "0x4000" && $NF != "0x10000") exit 1 }
        END { if (!n) exit 1 }'
done
mv "$apk" "$stage/fdsdk-android-arm64.aar" dist/
(cd dist && sha256sum fdsdk-galaxy-arm64.apk fdsdk-android-arm64.aar fdsdk-android-arm64-106.zip \
    > SHA256SUMS.txt && sha256sum -c SHA256SUMS.txt)
