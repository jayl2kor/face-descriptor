#ifndef FDSDK_H
#define FDSDK_H

#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define FD_CAPACITY 64
#define FD_ABI_VERSION 2

typedef struct fd_engine fd_engine;
enum fd_status { FD_OK = 0, FD_INVALID = 1, FD_MODEL_ERROR = 2, FD_NO_MEMORY = 3 };
enum fd_mode {
    FD_FAST = 0,
    FD_BALANCED = 1,
    FD_ACCURATE = 2,
    FD_CLOSE = 3,
    FD_ADAPTIVE = 4,
    FD_PHOTO = 5
};
enum fd_format {
    FD_BGR = 0,
    FD_RGB = 1,
    FD_BGRA = 2,
    FD_RGBA = 3,
    FD_NV12 = 4,
    FD_NV21 = 5,
    FD_I420 = 6
};
enum fd_flags {
    FD_OVERFLOW = 1,
    FD_RESET = 2,
    FD_PREDICTION = 4,
    FD_PARTIAL_SCAN = 8,
    FD_INVALID_RESULT = 16
};
enum fd_source { FD_GLOBAL = 0, FD_TILE = 1, FD_PREDICTED = 2, FD_REFINED = 3, FD_MOTION = 4 };

typedef struct {
    /* At 96, video can adapt to 80 and add local or 224/320 passes. */
    int32_t input_long; /* multiple of 32, 96..1280 */
    int32_t square;     /* pad to a square instead of the smallest stride grid */
    int32_t max_faces;
    int32_t tile_size;       /* original pixels, 0 disables supplementary scan */
    int32_t tile_budget;     /* video only, 0 scans all tiles */
    int32_t refine_interval; /* video, 0 disables the larger global pass */
    int32_t hold_frames;     /* prediction lifetime, video only */
    float score, nms_iou, min_face, tile_overlap;
    int32_t motion_regions; /* video only, 0..8 additional regions per frame */
} fd_options;

/* Caller owns all planes. Strides in bytes. 4:2:0 input is BT.601 limited range. */
typedef struct {
    const uint8_t* planes[3];
    int32_t strides[3];
    int32_t width, height, format;
    int32_t rotation; /* clockwise degrees needed to make the image upright */
} fd_image;

typedef struct {
    float x, y, width, height, score;
    float points[10]; /* sensor xy, two eyes, nose, two mouth corners */
    int32_t source;
    uint64_t id; /* stream-local only, zero in image mode */
    int64_t last_detection_us;
} fd_face;

typedef struct {
    double acquire_ms, preprocess_ms, inference_ms, decode_ms;
    double nms_ms, track_ms, delivery_ms, total_ms;
    /* Width and height are the first pass on this frame. The 96px video
     * preset can select an 80px full-frame pass for stable close-ups. */
    int32_t calls, model_width, model_height, candidates;
} fd_times;

typedef struct {
    fd_face faces[FD_CAPACITY];
    fd_times times;
    int64_t timestamp_us;
    int32_t count, available, flags, width, height;
} fd_result;

#define FD_LANDMARK_MAX 280
typedef struct fd_mesh fd_mesh;
typedef struct {
    float points[FD_LANDMARK_MAX * 2];
    float presence, yaw, pitch, roll;
    int32_t count, pose_valid;
} fd_landmark_result;

/* Optional landmarks. Output ordering is defined in landmark-map.csv.
 * Only pass a face from this exact image. Low presence returns count=0.
 * mesh.fd supports 106/240/280 points. mesh-192.fd, mesh-192-wsp.fd,
 * mesh-112.fd, mesh-80.fd and mesh-64.fd support 106.
 * Pose degrees are approximate, in the source camera frame. */
int fd_mesh_create(const char* model_path, fd_mesh** out);
/* Optional fixed-size batch executor. Workers includes the calling thread.
 * Model weights are shared. Use only one call at a time per mesh handle. */
int fd_mesh_create_workers(const char* model_path, int workers, fd_mesh** out);
/* Pair one mesh with a detector for sequential use on a single stream.
 * Serialize all calls on both handles. Either handle can be destroyed first.
 * Shared scratch is counted once, by fd_mesh_memory_bytes while paired.
 * Sum both byte queries to get the combined model and workspace allocation. */
int fd_mesh_create_for_engine(fd_engine* engine, const char* model_path, int workers, fd_mesh** out);
void fd_mesh_destroy(fd_mesh* mesh);
/* Nominal square landmark input side, or zero for a null handle.
 * WSP_192 samples the central 128x128 for faces >=96px on the long side. */
int fd_mesh_input_size(const fd_mesh* mesh);
/* Static name for the loaded graph. A null handle reports "none". */
const char* fd_mesh_model_name(const fd_mesh* mesh);
size_t fd_mesh_memory_bytes(const fd_mesh* mesh);
int fd_landmarks(fd_mesh* mesh, const fd_image* image, const fd_face* face, int count,
                 fd_landmark_result* out);
/* Evaluate 0..FD_CAPACITY observations from this image, preserving input order.
 * Allocate face_count outputs. Predictions are rejected. As for fd_landmarks,
 * check every output count for low presence even if the call returned FD_OK. */
int fd_landmarks_batch(fd_mesh* mesh, const fd_image* image, const fd_face* faces, int face_count,
                       int point_count, fd_landmark_result* out);

int fd_defaults(int mode, fd_options* out);
int fd_create(const char* model_path, const fd_options* options, fd_engine** out);
void fd_destroy(fd_engine* engine);
void fd_reset(fd_engine* engine);
size_t fd_memory_bytes(const fd_engine* engine);
const char* fd_backend(void);
int fd_abi_version(void);

/* One engine per concurrent stream. Image calls do not advance video state.
 * All returned coordinates are in the original, unrotated source frame. */
int fd_detect(fd_engine* engine, const fd_image* image, fd_result* out);
int fd_process(fd_engine* engine, const fd_image* image, int64_t timestamp_us, fd_result* out);

/* Black out expanded boxes on the matching BGR frame. Invalid, truncated or
 * partial results black out the entire valid destination and return FD_INVALID. */
int fd_redact_bgr(uint8_t* bgr, int width, int height, int stride, const fd_result* result,
                  float margin);
#ifdef __cplusplus
}
#endif
#endif
