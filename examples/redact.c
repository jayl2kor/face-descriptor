/* A single-stream consumer. Call fd_create once, then submit decoded frames in order. */
#include "fdsdk.h"
#include <string.h>

int redact_frame(fd_engine* stream, uint8_t* bgr, int w, int h, int stride, int64_t timestamp_us,
                 int required_observations) {
    fd_image image = {{bgr, 0, 0}, {stride, 0, 0}, w, h, FD_BGR, 0};
    fd_result result;
    int status = fd_process(stream, &image, timestamp_us, &result);
    int observed = 0;
    for (int i = 0; i < result.count; ++i)
        observed += result.faces[i].source != FD_PREDICTED;
    /* Drop the frame on any nonzero return, even when the black fallback succeeded. */
    if (status != FD_OK || observed < required_observations) {
        fd_redact_bgr(bgr, w, h, stride, 0, 0.35f);
        return status == FD_OK ? FD_INVALID : status;
    }
    return fd_redact_bgr(bgr, w, h, stride, &result, 0.35f);
}
