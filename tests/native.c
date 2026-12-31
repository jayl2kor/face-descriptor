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
    CHECK((argc >= 3 && argc <= 7) && fd_abi_version() == FD_ABI_VERSION);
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
    CHECK(fd_mesh_input_size(mesh) == 256 && fd_mesh_input_size(NULL) == 0);
    fd_face face = {0};
    fd_landmark_result lm;
    CHECK(fd_landmarks(mesh, &im, &face, 280, &lm) == FD_INVALID);
    face.width = 128;
    face.height = 128;
    CHECK(fd_landmarks(mesh, &im, &face, 280, &lm) == FD_OK);
    fd_mesh_destroy(mesh);
    CHECK(fd_mesh_create_workers(argv[2], 0, &mesh) == FD_INVALID && !mesh);
    CHECK(fd_mesh_create_workers(argv[2], 3, &mesh) == FD_OK);
    fd_landmark_result batch[2];
    fd_face observations[2] = {face, face};
    CHECK(fd_landmarks_batch(mesh, &im, NULL, 0, 106, NULL) == FD_OK);
    CHECK(fd_landmarks_batch(mesh, &im, observations, -1, 106, batch) == FD_INVALID);
    CHECK(fd_landmarks_batch(mesh, &im, observations, 2, 280, batch) == FD_OK);
    CHECK(batch[0].count == lm.count && batch[1].presence == lm.presence);
    observations[1].source = FD_PREDICTED;
    CHECK(fd_landmarks_batch(mesh, &im, observations, 2, 106, batch) == FD_INVALID);
    CHECK(batch[0].count == 0 && batch[1].count == 0);
    fd_mesh_destroy(mesh);
    CHECK(fd_mesh_create_for_engine(NULL, argv[2], 2, &mesh) == FD_INVALID && !mesh);
    CHECK(fd_defaults(FD_FAST, &opt) == FD_OK);
    opt.input_long = 480;
    CHECK(fd_create(argv[1], &opt, &engine) == FD_OK);
    CHECK(fd_mesh_create_for_engine(engine, argv[2], 0, &mesh) == FD_INVALID && !mesh);
    CHECK(fd_mesh_create_for_engine(engine, argv[1], 2, &mesh) == FD_MODEL_ERROR && !mesh);
    CHECK(fd_mesh_create_for_engine(engine, argv[2], 2, &mesh) == FD_OK);
    fd_mesh* extra = NULL;
    CHECK(fd_mesh_create_for_engine(engine, argv[2], 1, &extra) == FD_INVALID && !extra);
    observations[1] = face;
    im.height = 360;
    const size_t memory = fd_memory_bytes(engine) + fd_mesh_memory_bytes(mesh);
    CHECK(memory > 0 && memory <= 4000000);
    for (int i = 0; i < 2; ++i) {
        im.rotation = i * 90;
        CHECK(fd_detect(engine, &im, &r) == FD_OK);
        CHECK(fd_landmarks_batch(mesh, &im, observations, 2, 280, batch) == FD_OK);
        CHECK(fd_memory_bytes(engine) + fd_mesh_memory_bytes(mesh) == memory);
    }
    printf("paired_bytes=%zu\n", memory);
    // A later square input grows the shared allocation. Workers must re-read
    // the new address, including when only the mesh handle remains alive.
    im.height = 640;
    CHECK(fd_detect(engine, &im, &r) == FD_OK);
    CHECK(fd_landmarks_batch(mesh, &im, observations, 2, 280, batch) == FD_OK);
    CHECK(batch[0].presence == lm.presence && batch[1].presence == lm.presence);
    fd_mesh_destroy(mesh);
    CHECK(fd_detect(engine, &im, &r) == FD_OK);
    CHECK(fd_mesh_create_for_engine(engine, argv[2], 2, &mesh) == FD_OK);
    fd_destroy(engine);
    CHECK(fd_landmarks_batch(mesh, &im, observations, 2, 280, batch) == FD_OK);
    CHECK(batch[0].presence == lm.presence && batch[1].presence == lm.presence);
    fd_mesh_destroy(mesh);
    CHECK(!strcmp(fd_mesh_model_name(NULL), "none"));
    for (int model = 3; model < argc; ++model) {
        CHECK(fd_create(argv[1], &opt, &engine) == FD_OK);
        CHECK(fd_mesh_create_for_engine(engine, argv[model], 2, &mesh) == FD_OK);
        CHECK(fd_mesh_input_size(mesh) == (model == 6 ? 80 : model == 5 ? 112 : 192));
        CHECK(!strcmp(fd_mesh_model_name(mesh), model == 3   ? "FAST_192"
                                                : model == 4 ? "WSP_192"
                                                : model == 5 ? "NEAR_112"
                                                             : "LITE_80"));
        im.height = 360;
        const size_t bytes = fd_memory_bytes(engine) + fd_mesh_memory_bytes(mesh);
        CHECK(bytes <= 4000000);
        CHECK(fd_landmarks(mesh, &im, &face, 240, &lm) == FD_INVALID);
        CHECK(fd_landmarks_batch(mesh, &im, observations, 2, 280, batch) == FD_INVALID);
        for (int angle = 0; angle < 360; angle += 90) {
            im.rotation = angle;
            CHECK(fd_detect(engine, &im, &r) == FD_OK);
            CHECK(fd_landmarks(mesh, &im, &face, 106, &lm) == FD_OK);
            CHECK(fd_landmarks_batch(mesh, &im, observations, 2, 106, batch) == FD_OK);
            CHECK(batch[0].presence == lm.presence && batch[1].presence == lm.presence);
            CHECK(fd_memory_bytes(engine) + fd_mesh_memory_bytes(mesh) == bytes);
        }
        printf("paired_%s_bytes=%zu\n", fd_mesh_model_name(mesh), bytes);
        fd_mesh_destroy(mesh);
        fd_destroy(engine);
    }
    free(data);
    return 0;
}
