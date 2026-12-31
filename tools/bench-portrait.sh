#!/system/bin/sh
# Run from the unzipped Android bundle. One JSON object per input/edge pair.
set -eu
cd "$(dirname "$0")"
export LD_LIBRARY_PATH="$PWD/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
case "${3:-192}" in
    192) mesh=mesh-192.fd ;;
    256) mesh=mesh.fd ;;
    *) echo "Choose landmark input 192 or 256" >&2; exit 2 ;;
esac
for width in 720 1080 360; do
    for edge in 224 320 480; do
        ./bin/fd_live_bench share/fdsdk/yunet.fd "share/fdsdk/$mesh" \
            "input-$width.nv12" "$width" "$((width * 16 / 9))" 0 "$edge" \
            "${1:-600}" "${2:-30}" 10 2 1 every
    done
done
