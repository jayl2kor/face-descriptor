package org.fdsdk;

import java.io.File;
import java.io.FileInputStream;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.util.Arrays;

/** Runs the AAR classes against the host build of the same JNI sources. */
public final class Smoke {
    private static final int WIDTH = 3840, HEIGHT = 2160, LUMA = WIDTH * HEIGHT, OFFSET = 17;

    private static void check(boolean ok) {
        if (!ok) throw new AssertionError();
    }

    private static void invalid(Runnable run) {
        try {
            run.run();
            throw new AssertionError("Invalid buffer accepted");
        } catch (IllegalArgumentException expected) {
            // Expected.
        }
    }

    private static void verify(Face106.Result result) {
        check(result.size() == 10 && result.available() == 10 && result.complete());
        for (int i = 0; i < result.size(); ++i) {
            check(result.pointCount(i) == 106);
            check(result.boxes[i * 5 + 2] > 0 && result.boxes[i * 5 + 3] > 0);
        }
        for (float coord : result.xy) check(Float.isFinite(coord));
    }

    public static void main(String[] args) throws Exception {
        File models = new File(args[0]);
        File input = new File(args[1]);
        ByteBuffer pixels = ByteBuffer.allocateDirect(OFFSET + LUMA * 3 / 2);
        pixels.position(OFFSET);
        try (FileInputStream in = new FileInputStream(input); FileChannel channel = in.getChannel()) {
            while (pixels.hasRemaining()) check(channel.read(pixels) > 0);
        }
        pixels.position(OFFSET);
        Face106.Result result = new Face106.Result();
        Face106 sdk = new Face106(models, 320);
        try (Face106 session = sdk) {
            session.process(pixels, WIDTH, HEIGHT, WIDTH, Face106.Yuv.NV12, 0, 0, result);
            check(pixels.position() == OFFSET);
            verify(result);
            check(session.memoryBytes() > 0 && session.memoryBytes() <= 4_000_000);
            float[] reference = result.xy.clone();
            for (int i = OFFSET + LUMA; i < pixels.limit(); i += 2) {
                byte u = pixels.get(i);
                pixels.put(i, pixels.get(i + 1));
                pixels.put(i + 1, u);
            }
            session.reset();
            session.process(pixels, WIDTH, HEIGHT, WIDTH, Face106.Yuv.NV21, 0, 0, result);
            verify(result);
            check(Arrays.equals(reference, result.xy));
            invalid(() -> session.process(pixels, WIDTH, HEIGHT, WIDTH, Face106.Yuv.NV21, 0, -1, result));
            check(!result.complete() && result.size() == 0);
            invalid(() -> session.process(pixels, WIDTH, HEIGHT, WIDTH, Face106.Yuv.NV21, 45, 1, result));
            pixels.limit(pixels.limit() - 1);
            invalid(() -> session.process(pixels, WIDTH, HEIGHT, WIDTH, Face106.Yuv.NV21, 0, 1, result));
            invalid(() -> session.process(ByteBuffer.allocate(8), WIDTH, HEIGHT, WIDTH,
                                           Face106.Yuv.NV21, 0, 1, result));
            check(result.size() == 0);
            ByteBuffer black = ByteBuffer.allocateDirect(256 * 256 * 3 / 2);
            session.process(black, 256, 256, 256, Face106.Yuv.NV12, 90, 2, result);
            check(result.size() == 0 && !result.complete());
        }
        sdk.close();
        try {
            sdk.reset();
            throw new AssertionError("Use after close");
        } catch (IllegalStateException expected) {
            // Expected.
        }
        Replay.measure(models, input, new File(args[2]), 480, 2, 0);
        System.out.println("Java/JNI direct NV12, NV21, empty frame, invalid input, reset and close OK");
    }
}
