#include "fdsdk.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(c)                                                                                        \
    do {                                                                                                \
        if (!(c)) {                                                                                     \
            fprintf(stderr, "failed at line %d, %s\n", __LINE__, #c);                                   \
            return 1;                                                                                   \
        }                                                                                               \
    } while (0)
int main(int argc, char** argv) {
    CHECK(argc == 3 && fd_abi_version() == FD_ABI_VERSION);
    fd_options opt;
    fd_engine* engine = NULL;
    fd_result r;
    CHECK(fd_defaults(-1, &opt) == FD_INVALID && fd_defaults(FD_FAST, &opt) == FD_OK);
    CHECK(fd_create(argv[2], &opt, &engine) == FD_MODEL_ERROR && engine == NULL);
    opt.score = NAN;
    CHECK(fd_create(argv[1], &opt, &engine) == FD_INVALID);
    CHECK(fd_defaults(FD_FAST, &opt) == FD_OK);
    CHECK(fd_create(argv[1], &opt, &engine) == FD_OK);
    uint8_t* data = malloc(640 * 640 * 4);
    CHECK(data);
    memset(data, 127, 640 * 640 * 4);
    fd_image im = {{data, NULL, NULL}, {640 * 4, 0, 0}, 640, 640, FD_RGBA, 0};
    CHECK(fd_process(engine, &im, -1, &r) == FD_INVALID && r.flags == FD_INVALID_RESULT);
    CHECK(fd_detect(engine, &im, &r) == FD_OK && r.count == 0 && r.times.calls == 1);
    CHECK(fd_memory_bytes(engine) < 4000000);
    CHECK(fd_process(engine, &im, 0, &r) == FD_OK && (r.flags & FD_RESET));
    CHECK(fd_process(engine, &im, 33333, &r) == FD_OK && !r.flags);
    im.width = 127;
    CHECK(fd_detect(engine, &im, &r) == FD_INVALID);
    im.width = 128;
    im.height = 128;
    im.format = FD_NV12;
    CHECK(fd_detect(engine, &im, &r) == FD_INVALID);
    im.planes[1] = data + 128 * 128;
    im.strides[0] = im.strides[1] = 128;
    CHECK(fd_detect(engine, &im, &r) == FD_OK);
    im.rotation = 1;
    CHECK(fd_detect(engine, &im, &r) == FD_INVALID);
    CHECK(fd_redact_bgr(data, 128, 128, 384, &r, 0.3f) == FD_INVALID);
    CHECK(data[0] == 0 && data[128 * 128 * 3 - 1] == 0 && data[128 * 128 * 3] == 127);
    fd_destroy(engine);
    CHECK(fd_defaults(FD_ACCURATE, &opt) == FD_OK);
    CHECK(fd_create(argv[1], &opt, &engine) == FD_OK);
    im = (fd_image){{data, NULL, NULL}, {640 * 3, 0, 0}, 640, 640, FD_BGR, 90};
    CHECK(fd_detect(engine, &im, &r) == FD_OK && fd_memory_bytes(engine) < 10000000);
    printf("backend=%s accurate_bytes=%zu\n", fd_backend(), fd_memory_bytes(engine));
    fd_destroy(engine);
    fd_mesh* mesh = NULL;
    CHECK(fd_mesh_create(argv[2], &mesh) == FD_OK);
    fd_face face = {0};
    fd_landmark_result lm;
    CHECK(fd_landmarks(mesh, &im, &face, 280, &lm) == FD_INVALID);
    face.width = 128;
    face.height = 128;
    CHECK(fd_landmarks(mesh, &im, &face, 280, &lm) == FD_OK);
    fd_mesh_destroy(mesh);
    free(data);
    return 0;
}
