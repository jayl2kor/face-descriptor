#!/system/bin/sh
# Run from the unzipped Android bundle. One JSON object per input/edge pair.
set -eu
cd "$(dirname "$0")"
export LD_LIBRARY_PATH="$PWD/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
case "${3:-64}" in
    64) mesh=mesh-64.fd ;;
    80) mesh=mesh-80.fd ;;
    112) mesh=mesh-112.fd ;;
    wsp) mesh=mesh-192-wsp.fd ;;
    192) mesh=mesh-192.fd ;;
    256) mesh=mesh.fd ;;
    *) echo "Choose 64, 80, 112, wsp, 192 or 256" >&2; exit 2 ;;
esac
case "${4:-1}" in 1|2) ;; *) echo "Choose 1 or 2 CPU threads" >&2; exit 2 ;; esac
case "${5:-nv12}" in nv12|rgba) ;; *) echo "Choose nv12 or rgba" >&2; exit 2 ;; esac
case "${6:-1}" in
    1) stem=input ;;
    2) stem=duo ;;
    *) echo "Choose 1 or 2 faces" >&2; exit 2 ;;
esac
for width in 720 1080 360; do
    for edge in 96 128 160 224 320 480; do
        ./bin/fd_live_bench share/fdsdk/yunet.fd "share/fdsdk/$mesh" \
            "$stem-$width.nv12" "$width" "$((width * 16 / 9))" 0 "$edge" \
            "${1:-600}" "${2:-30}" 10 "${4:-1}" "${6:-1}" every "${5:-nv12}"
    done
done
