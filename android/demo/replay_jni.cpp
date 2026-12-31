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
                                                            jint edge, jint frames, jint fps) {
    if (!detector || !mesh || !input || !output || (edge != 320 && edge != 480) || frames < 1 ||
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
    char count[16];
    std::snprintf(count, sizeof(count), "%d", frames);
    const char* args[] = {"FDSDK",     network.value,
                          model.value, raw.value,
                          "3840",      "2160",
                          "0",         edge == 320 ? "320" : "480",
                          count,       fps == 30 ? "30" : "0",
                          "10",        "2",
                          "10",        "every"};
    int rc;
    try {
        rc = fd_replay(14, args, file);
    } catch (...) {
        rc = 3;
    }
    return std::fclose(file) == 0 ? rc : 7;
}
