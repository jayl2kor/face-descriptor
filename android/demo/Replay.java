package org.fdsdk;

import java.io.File;
import java.io.IOException;

final class Replay {
    static { System.loadLibrary("fdsdk_replay"); }

    static void measure(File models, File input, File output, int width, int edge, int frames, int fps,
                        Face106.Model model, int workers, boolean rgba, int faces)
            throws IOException {
        int status = run(new File(models, "yunet.fd").getAbsolutePath(),
                         new File(models, model.file).getAbsolutePath(),
                         input.getAbsolutePath(), output.getAbsolutePath(), width, edge, frames, fps,
                         workers, rgba, faces);
        if (status != 0) throw new IOException("샘플 재생 실패 (코드 " + status + ")");
    }

    private static native int run(String detector, String mesh, String input, String output,
                                  int width, int edge, int frames, int fps, int workers, boolean rgba, int faces);
}
