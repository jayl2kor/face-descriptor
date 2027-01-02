package org.fdsdk;

import android.content.Context;
import android.graphics.Bitmap;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;

/** One CPU stream. Single-threaded unless a second worker is requested. Close after use. */
public final class Face106 implements AutoCloseable {
    static { System.loadLibrary("fdsdk_jni"); }

    public static final int MAX_FACES = 10;
    public static final int POINTS = 106;
    public enum Yuv { NV12, NV21 }
    public enum Model {
        FAST_192("mesh-192.fd"), STANDARD_256("mesh.fd"),
        /** 128px luminance core for large faces, full 192px RGB for small faces. */
        WSP_192("mesh-192-wsp.fd"),
        /** Compact 106-point regressor for one or two large faces. */
        NEAR_112("mesh-112.fd"),
        /** Lower latency, reduced spatial detail. Trained for close 1-2 person video. */
        LITE_80("mesh-80.fd"),
        /** Single-core default for 96px close-up video. Uses the original image for iris detail. */
        LITE_64("mesh-64.fd");

        final String file;
        Model(String file) { this.file = file; }
    }

    /** Reuse one result per stream. Ignore slots at and after size(). */
    public static final class Result {
        private final int[] meta = new int[3 + MAX_FACES];
        /** Left, top, width, height, score for each face, in original image pixels. */
        public final float[] boxes = new float[5 * MAX_FACES];
        /** x,y pairs. Face i starts at 212*i. Only valid when pointCount(i) == 106. */
        public final float[] xy = new float[2 * POINTS * MAX_FACES];
        public int size() { return meta[0]; }
        public int available() { return meta[1]; }
        public int flags() { return meta[2]; }
        /** True for a nonempty, untruncated set of current detections with all 106 points. */
        public boolean complete() {
            // FD_RESET alone is allowed when starting a new stream.
            if (size() == 0 || size() != available() || (flags() & ~2) != 0) return false;
            for (int i = 0; i < size(); i++) if (pointCount(i) != POINTS) return false;
            return true;
        }
        private void clear() { meta[0] = meta[1] = meta[2] = 0; }
        public int pointCount(int face) {
            if (face < 0 || face >= size()) throw new IndexOutOfBoundsException();
            return meta[3 + face];
        }
    }

    private long handle;

    /** Load once off the UI thread. Uses LITE_64 at 96px, otherwise WSP_192. Runs on the caller. */
    public static Face106 open(Context context, int edge) throws IOException {
        return open(context, edge, defaultModel(edge));
    }

    /** Choose the landmark model independently of the detector input size. */
    public static Face106 open(Context context, int edge, Model model) throws IOException {
        return open(context, edge, model, 1);
    }

    /** workers includes the caller. One does not start an inference thread. */
    public static Face106 open(Context context, int edge, Model model, int workers) throws IOException {
        return new Face106(prepareModels(context, model), edge, model, workers);
    }

    static File prepareModels(Context context, Model model) throws IOException {
        if (model == null) throw new IllegalArgumentException("Missing landmark model");
        File dir = new File(context.getNoBackupFilesDir(), "fdsdk-106-v1");
        if (!dir.isDirectory() && !dir.mkdirs() && !dir.isDirectory())
            throw new IOException("Cannot prepare FDSDK models");
        copyAsset(context, "fdsdk/yunet.fd", new File(dir, "yunet.fd"));
        copyAsset(context, "fdsdk/" + model.file, new File(dir, model.file));
        return dir;
    }

    private static void copyAsset(Context context, String name, File target) throws IOException {
        File tmp = File.createTempFile("model-", ".tmp", target.getParentFile());
        try {
            try (InputStream in = context.getAssets().open(name);
                 FileOutputStream out = new FileOutputStream(tmp)) {
                byte[] buffer = new byte[16384];
                int n;
                while ((n = in.read(buffer)) != -1) out.write(buffer, 0, n);
            }
            if (!tmp.renameTo(target)) throw new IOException("Cannot install " + name);
        } finally {
            if (tmp.exists()) tmp.delete();
        }
    }

    private static Model defaultModel(int edge) {
        return edge == 96 ? Model.LITE_64 : Model.WSP_192;
    }

    Face106(File models, int edge) throws IOException {
        this(models, edge, defaultModel(edge));
    }

    Face106(File models, int edge, Model model) throws IOException {
        this(models, edge, model, 1);
    }

    Face106(File models, int edge, Model model, int workers) throws IOException {
        if (workers != 1 && workers != 2) throw new IllegalArgumentException("Use 1 or 2 workers");
        if (model == null) throw new IllegalArgumentException("Missing landmark model");
        if (edge != 96 && edge != 128 && edge != 160 && edge != 224 && edge != 320 && edge != 480)
            throw new IllegalArgumentException("Use 96, 128, 160, 224, 320 or 480");
        handle = create(new File(models, "yunet.fd").getAbsolutePath(),
                        new File(models, model.file).getAbsolutePath(), edge, workers);
        if (handle == 0) throw new IOException("Cannot initialize FDSDK");
    }

    private long requireOpen() {
        if (handle == 0) throw new IllegalStateException("Face106 is closed");
        return handle;
    }

    /** For occasional photos. Pixel copying is separate from native SDK workspace. */
    public synchronized void detect(Bitmap bitmap, Result out) {
        if (out == null) throw new IllegalArgumentException("Missing output");
        out.clear();
        requireOpen();
        if (bitmap == null || bitmap.isRecycled() || bitmap.getConfig() != Bitmap.Config.ARGB_8888)
            throw new IllegalArgumentException("Expected an ARGB_8888 software bitmap");
        ByteBuffer pixels = ByteBuffer.allocateDirect(bitmap.getByteCount());
        bitmap.copyPixelsToBuffer(pixels);
        pixels.flip();
        evaluate(pixels, bitmap.getWidth(), bitmap.getHeight(), bitmap.getRowBytes(), 3, 0, -1, out);
    }

    /** Direct, contiguous Y then UV/VU planes with the same row stride. No input copy.
     * The first Y byte is at position(). Rotation is clockwise to upright. */
    public synchronized void process(ByteBuffer pixels, int width, int height, int stride,
                                     Yuv format, int rotation, long timestampUs, Result out) {
        if (out == null) throw new IllegalArgumentException("Missing output");
        out.clear();
        if (format == null || timestampUs < 0)
            throw new IllegalArgumentException("Missing YUV layout or timestamp");
        evaluate(pixels, width, height, stride, format == Yuv.NV12 ? 4 : 5,
                 rotation, timestampUs, out);
    }

    /** Direct RGBA8888, top row first. Stride is in bytes. No Bitmap or frame copy. */
    public synchronized void processRgba(ByteBuffer pixels, int width, int height, int stride,
                                         int rotation, long timestampUs, Result out) {
        if (out == null) throw new IllegalArgumentException("Missing output");
        out.clear();
        if (timestampUs < 0) throw new IllegalArgumentException("Missing timestamp");
        evaluate(pixels, width, height, stride, 3, rotation, timestampUs, out);
    }

    private void evaluate(ByteBuffer pixels, int width, int height, int stride, int format,
                          int rotation, long timestampUs, Result out) {
        long session = requireOpen();
        if (pixels == null || !pixels.isDirect())
            throw new IllegalArgumentException("Expected direct pixel buffer");
        int status = run(session, pixels.slice(), width, height, stride, format, rotation,
                         timestampUs, out.meta, out.boxes, out.xy);
        if (status == 1) throw new IllegalArgumentException("Invalid image layout, size or rotation");
        if (status != 0) throw new IllegalStateException("FDSDK status " + status);
    }

    public synchronized long memoryBytes() { return memory(requireOpen()); }
    public synchronized void reset() { resetStream(requireOpen()); }

    @Override public synchronized void close() {
        if (handle != 0) {
            destroy(handle);
            handle = 0;
        }
    }

    private static native long create(String detector, String mesh, int edge, int workers);
    private static native int run(long handle, ByteBuffer data, int width, int height, int stride,
                                  int format, int rotation, long timestampUs, int[] meta,
                                  float[] boxes, float[] xy);
    private static native long memory(long handle);
    private static native void resetStream(long handle);
    private static native void destroy(long handle);
}
