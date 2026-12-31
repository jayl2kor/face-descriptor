#include "live_bench.h"
#include <jni.h>

namespace {
struct Path {
    JNIEnv* env;
    jstring source;
    const char* value;
    Path(JNIEnv* env, jstring source)
        : env(env), source(source), value(env->GetStringUTFChars(source, nullptr)) {}
    ~Path() {
        if (value)
            env->ReleaseStringUTFChars(source, value);
    }
};
} // namespace

extern "C" JNIEXPORT jint JNICALL Java_org_fdsdk_Replay_run(JNIEnv* env, jclass, jstring detector,
                                                            jstring mesh, jstring input, jstring output,
                                                            jint width, jint edge, jint frames, jint fps,
                                                            jint workers, jboolean rgba, jint faces) {
    if (!detector || !mesh || !input || !output ||
        (width == 3840 ? faces != 10 : (faces != 1 && faces != 2)) || (workers != 1 && workers != 2) ||
        (edge != 96 && edge != 128 && edge != 160 && edge != 224 && edge != 320 && edge != 480) ||
        (width != 360 && width != 720 && width != 1080 && width != 3840) || frames < 1 ||
        frames > 3600 || (fps != 0 && fps != 30))
        return 2;
    Path network(env, detector);
    if (!network.value)
        return 2;
    Path model(env, mesh);
    if (!model.value)
        return 2;
    Path raw(env, input);
    if (!raw.value)
        return 2;
    Path result(env, output);
    if (!result.value)
        return 2;
    FILE* file = std::fopen(result.value, "wb");
    if (!file)
        return 7;
    const bool group = width == 3840;
    char count[16], w[16], h[16], size[16];
    std::snprintf(w, sizeof(w), "%d", width);
    std::snprintf(h, sizeof(h), "%d", group ? 2160 : width * 16 / 9);
    std::snprintf(size, sizeof(size), "%d", edge);
    std::snprintf(count, sizeof(count), "%d", frames);
    const char* args[] = {"FDSDK",
                          network.value,
                          model.value,
                          raw.value,
                          w,
                          h,
                          "0",
                          size,
                          count,
                          fps == 30 ? "30" : "0",
                          "10",
                          workers == 1 ? "1" : "2",
                          group ? "10" : (faces == 2 ? "2" : "1"),
                          "every",
                          rgba ? "rgba" : "nv12"};
    int rc;
    try {
        rc = fd_replay(15, args, file);
    } catch (...) {
        rc = 3;
    }
    return std::fclose(file) == 0 ? rc : 7;
}
