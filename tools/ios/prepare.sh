#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
input=${FD_REPLAY_INPUT:-"$PWD/input.nv12"}
if [[ ! -s "$input" ]]; then
    echo 'Set FD_REPLAY_INPUT to a 3840x2160 NV12 file or use the packaged project.' >&2
    exit 1
fi
cmake -S . -B build-ios-replay -G Xcode \
  -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=iphoneos -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=13.0 -DBUILD_TESTING=OFF -DBUILD_SHARED_LIBS=OFF \
  -DFD_TOOLS=OFF -DFD_IOS_REPLAY=ON -DFD_REPLAY_INPUT="$input" \
  -DFD_TUNE_A10="${FD_TUNE_A10:-ON}" \
  -DFD_BUNDLE_ID="${FD_BUNDLE_ID:-org.example.fdsdk.replay}"
echo 'Open build-ios-replay/fdsdk.xcodeproj and select FDReplay, Release, and your signing team.'
