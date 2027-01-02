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
        for (int threads : new int[]{0, 3}) {
            try (Face106 ignored = new Face106(models, 320, Face106.Model.WSP_192, threads)) {
                throw new AssertionError("Invalid worker count");
            } catch (IllegalArgumentException expected) {
                // Expected.
            }
        }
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
        Replay.measure(models, input, new File(args[2]), WIDTH, 480, 2, 0, Face106.Model.STANDARD_256, 2, false, 10);
        Replay.measure(models, input, new File(args[2] + "-192"), WIDTH, 480, 2, 0, Face106.Model.FAST_192, 2, false, 10);
        Replay.measure(models, input, new File(args[2] + "-wsp"), WIDTH, 480, 2, 0,
                       Face106.Model.WSP_192, 1, false, 10);
        File portrait = new File(input.getParentFile(), "input-720.nv12");
        ByteBuffer frame = ByteBuffer.allocateDirect(720 * 1280 * 3 / 2);
        try (FileInputStream in = new FileInputStream(portrait);
             Face106 session = new Face106(models, 224)) {
            while (frame.hasRemaining()) check(in.getChannel().read(frame) > 0);
            frame.flip();
            session.process(frame, 720, 1280, 720, Face106.Yuv.NV12, 0, 0, result);
            check(result.size() == 1 && result.complete() && result.pointCount(0) == 106);
            check(session.memoryBytes() > 0 && session.memoryBytes() <= 4_000_000);
            ByteBuffer rgba = ByteBuffer.allocateDirect(720 * 1280 * 4);
            for (int i = 0; i < 720 * 1280; ++i) {
                byte y = frame.get(i);
                rgba.put(y).put(y).put(y).put((byte) 255);
            }
            rgba.flip();
            session.processRgba(rgba, 720, 1280, 2880, 0, 33333, result);
            check(result.size() == 1 && result.pointCount(0) == 106 && rgba.position() == 0);
            invalid(() -> session.processRgba(rgba, 720, 1280, 720, 0, 66666, result));
            invalid(() -> session.processRgba(rgba, 720, 1280, 2880, 0, -1, result));
        }
        try (Face106 near = new Face106(models, 96);
             Face106 explicit = new Face106(models, 96, Face106.Model.LITE_64, 1);
             FileInputStream in = new FileInputStream(new File(input.getParentFile(), "duo-720.nv12"))) {
            frame.clear();
            while (frame.hasRemaining()) check(in.getChannel().read(frame) > 0);
            frame.flip();
            Face106.Result expected = new Face106.Result();
            Face106.Result actual = new Face106.Result();
            for (int step = 0; step < 4; ++step) {
                near.process(frame, 720, 1280, 720, Face106.Yuv.NV12, 0, step * 33333L, actual);
                explicit.process(frame, 720, 1280, 720, Face106.Yuv.NV12, 0, step * 33333L, expected);
                check(actual.complete() && actual.size() == 2 && expected.complete() && expected.size() == 2);
                check(Arrays.equals(actual.xy, expected.xy) && Arrays.equals(actual.boxes, expected.boxes));
                check(near.memoryBytes() == explicit.memoryBytes() && near.memoryBytes() <= 4_000_000);
            }
        }
        for (int w : new int[]{360, 720, 1080}) {
            File raw = new File(input.getParentFile(), "input-" + w + ".nv12");
            for (int edge : new int[]{96, 128, 160, 224, 320, 480}) {
                File duo = new File(input.getParentFile(), "duo-" + w + ".nv12");
                for (boolean rgba : new boolean[]{false, true}) {
                    File report = new File(args[2] + "-duo-" + w + "-" + edge + (rgba ? "-rgba" : ""));
                    Replay.measure(models, duo, report, w, edge, 4, 0, Face106.Model.WSP_192, 1, rgba, 2);
                    Replay.measure(models, duo, new File(report + "-near"), w, edge, 4, 0,
                                   Face106.Model.NEAR_112, 1, rgba, 2);
                    Replay.measure(models, duo, new File(report + "-lite"), w, edge, 4, 0,
                                   Face106.Model.LITE_80, 1, rgba, 2);
                    Replay.measure(models, duo, new File(report + "-lite64"), w, edge, 4, 0,
                                   Face106.Model.LITE_64, 1, rgba, 2);
                }
                for (Face106.Model model : Face106.Model.values()) {
                    File out = new File(args[2] + "-" + w + "-" + edge + "-" + model.name());
                    Replay.measure(models, raw, out, w, edge, 4, 0, model, 1, false, 1);
                    if (model == Face106.Model.WSP_192 || model == Face106.Model.NEAR_112 ||
                            model == Face106.Model.LITE_80 || model == Face106.Model.LITE_64) {
                        Replay.measure(models, raw, new File(out + "-rgba"), w, edge, 4, 0, model, 1, true, 1);
                        Replay.measure(models, raw, new File(out + "-pair"), w, edge, 4, 0, model, 2, false, 1);
                    }
                }
            }
        }
        System.out.println("Java/JNI direct NV12, NV21, empty frame, invalid input, reset and close OK");
    }
}
