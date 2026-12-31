#!/usr/bin/env bash
# Build the C ABI and package data using an installed platform toolchain.
set -euo pipefail
cd "$(dirname "$0")/.."
target=${1:?choose ios, macos, android, or native}
build="build-$target-sdk"
args=(-DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF -DFD_TOOLS=OFF -DCMAKE_BUILD_TYPE=Release)
case "$target" in
  ios)
    args+=(-G Xcode -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=iphoneos -DCMAKE_OSX_ARCHITECTURES=arm64
           -DCMAKE_OSX_DEPLOYMENT_TARGET=13.0 -DCMAKE_XCODE_ATTRIBUTE_CODE_SIGNING_ALLOWED=NO)
    ;;
  macos)
    args+=(-DCMAKE_OSX_ARCHITECTURES=arm64)
    ;;
  android)
    args+=("-DCMAKE_TOOLCHAIN_FILE=${ANDROID_NDK_HOME:?set ANDROID_NDK_HOME}/build/cmake/android.toolchain.cmake"
            -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-24 -DBUILD_SHARED_LIBS=ON -DFD_TOOLS=ON
            "-DFD_ANDROID_FP16=${FD_ANDROID_FP16:-ON}")
    ;;
  native) args+=(-DFD_TOOLS=ON) ;;
  *) echo "Unknown target $target" >&2; exit 2 ;;
esac
cmake -S . -B "$build" "${args[@]}"
cmake --build "$build" --config Release --parallel 4
cmake --install "$build" --config Release --prefix "$PWD/dist/$target"
