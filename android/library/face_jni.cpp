#include "fdsdk.h"
#include <jni.h>
#include <memory>
#include <new>

namespace {
constexpr int max_faces = 10, points = 106;
struct Session {
    fd_engine* detector = nullptr;
    fd_mesh* mesh = nullptr;
    ~Session() {
        fd_mesh_destroy(mesh);
        fd_destroy(detector);
    }
};
Session* session(jlong value) {
    return reinterpret_cast<Session*>(value);
}
} // namespace

extern "C" JNIEXPORT jlong JNICALL Java_org_fdsdk_Face106_create(JNIEnv* env, jclass, jstring detector,
                                                                 jstring mesh, jint edge, jint workers) {
    if (!detector || !mesh || (workers != 1 && workers != 2) ||
        (edge != 96 && edge != 128 && edge != 160 && edge != 224 && edge != 320 && edge != 480))
        return 0;
    std::unique_ptr<Session> s(new (std::nothrow) Session);
    fd_options options{};
    if (!s || fd_defaults(FD_FAST, &options) != FD_OK)
        return 0;
    options.input_long = edge;
    options.max_faces = max_faces;
    options.hold_frames = 0;
    auto* name = env->GetStringUTFChars(detector, nullptr);
    if (!name)
        return 0;
    int rc = fd_create(name, &options, &s->detector);
    env->ReleaseStringUTFChars(detector, name);
    if (rc != FD_OK)
        return 0;
    name = env->GetStringUTFChars(mesh, nullptr);
    if (!name)
        return 0;
    rc = fd_mesh_create_for_engine(s->detector, name, workers, &s->mesh);
    env->ReleaseStringUTFChars(mesh, name);
    return rc == FD_OK ? reinterpret_cast<jlong>(s.release()) : 0;
}

extern "C" JNIEXPORT jint JNICALL Java_org_fdsdk_Face106_run(JNIEnv* env, jclass, jlong handle,
                                                             jobject buffer, jint width, jint height,
                                                             jint stride, jint format, jint rotation,
                                                             jlong timestamp, jintArray meta,
                                                             jfloatArray boxes, jfloatArray xy) {
    const auto* s = session(handle);
    const bool yuv = format == FD_NV12 || format == FD_NV21;
    if (!s || !buffer || !meta || !boxes || !xy || width < 128 || width > 16384 || height < 128 ||
        height > 16384 || (!yuv && format != FD_RGBA) || stride < width * (yuv ? 1 : 4) ||
        (yuv && ((width | height) & 1)) || env->GetArrayLength(meta) < max_faces + 3 ||
        env->GetArrayLength(boxes) < max_faces * 5 || env->GetArrayLength(xy) < max_faces * points * 2)
        return FD_INVALID;
    const auto* data = static_cast<const uint8_t*>(env->GetDirectBufferAddress(buffer));
    const jlong plane = jlong(stride) * height;
    if (!data || env->GetDirectBufferCapacity(buffer) < plane + (yuv ? plane / 2 : 0))
        return FD_INVALID;

    fd_image im{{data, yuv ? data + plane : nullptr, nullptr},
                {stride, stride, 0},
                width,
                height,
                format,
                rotation};
    fd_result result{};
    int rc = timestamp < 0 ? fd_detect(s->detector, &im, &result)
                           : fd_process(s->detector, &im, timestamp, &result);
    if (rc != FD_OK)
        return rc;
    fd_landmark_result marks[max_faces];
    rc = fd_landmarks_batch(s->mesh, &im, result.faces, result.count, points, marks);
    if (rc != FD_OK)
        return rc;
    jint status[3 + max_faces] = {result.count, result.available, result.flags};
    jfloat rects[max_faces * 5];
    for (int i = 0; i < result.count; ++i) {
        const auto& f = result.faces[i];
        rects[5 * i] = f.x;
        rects[5 * i + 1] = f.y;
        rects[5 * i + 2] = f.width;
        rects[5 * i + 3] = f.height;
        rects[5 * i + 4] = f.score;
        status[3 + i] = marks[i].count;
        env->SetFloatArrayRegion(xy, i * points * 2, points * 2, marks[i].points);
        if (env->ExceptionCheck())
            return FD_NO_MEMORY;
    }
    env->SetFloatArrayRegion(boxes, 0, result.count * 5, rects);
    if (env->ExceptionCheck())
        return FD_NO_MEMORY;
    env->SetIntArrayRegion(meta, 0, 3 + max_faces, status);
    return FD_OK;
}

extern "C" JNIEXPORT jlong JNICALL Java_org_fdsdk_Face106_memory(JNIEnv*, jclass, jlong handle) {
    const auto* s = session(handle);
    return fd_memory_bytes(s->detector) + fd_mesh_memory_bytes(s->mesh);
}
extern "C" JNIEXPORT void JNICALL Java_org_fdsdk_Face106_resetStream(JNIEnv*, jclass, jlong handle) {
    fd_reset(session(handle)->detector);
}
extern "C" JNIEXPORT void JNICALL Java_org_fdsdk_Face106_destroy(JNIEnv*, jclass, jlong handle) {
    delete session(handle);
}
