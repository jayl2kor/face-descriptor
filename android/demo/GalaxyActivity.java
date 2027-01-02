package org.fdsdk;

import android.app.Activity;
import android.content.Intent;
import android.graphics.Matrix;
import android.graphics.RectF;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.view.View;
import android.view.WindowManager;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.Spinner;
import android.widget.TextView;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public final class GalaxyActivity extends Activity {
    private static final int PICK_IMAGE = 106;
    private static final int INK = 0xFF102F30, GREEN = 0xFF006453, MUTED = 0xFF455F60;
    private static final int PAPER = 0xFFF3F7F6, WHITE = 0xFFFFFFFF;
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private ImageView preview;
    private TextView photoInfo, previewHint, report;
    private Photo photo;
    private int focus;
    private Button sample, choose, measure, share;
    private static final Face106.Model[] MODELS = {
        Face106.Model.LITE_64, Face106.Model.LITE_80, Face106.Model.NEAR_112, Face106.Model.WSP_192,
        Face106.Model.FAST_192, Face106.Model.STANDARD_256
    };
    private static final int[] EDGES = {96, 128, 160, 224, 320, 480};
    private static final int[] WIDTHS = {720, 720, 1080, 1080, 360, 360, 3840};
    private static final int[] FACES = {1, 2, 1, 2, 1, 2, 10};
    private static final int[] FRAMES = {600, 300, 300, 3600};
    private Spinner input, edge, landmark, workers, format, duration;
    private ProgressBar progress;
    private String json;
    private boolean measuring, interrupted;

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        getWindow().setStatusBarColor(INK);
        getWindow().setNavigationBarColor(INK);
        ScrollView scroll = new ScrollView(this);
        scroll.setBackgroundColor(PAPER);
        scroll.setFitsSystemWindows(true);
        LinearLayout body = column();
        body.setPadding(dp(18), dp(22), dp(18), dp(30));
        scroll.addView(body);
        text(body, "FDSDK     /     CPU", 13, GREEN, true);
        text(body, "얼굴 106점", 30, INK, true);
        text(body, Build.MODEL + "   ·   Android " + Build.VERSION.RELEASE, 14, MUTED, false);
        LinearLayout photos = card(body);
        preview = new ImageView(this);
        preview.setScaleType(ImageView.ScaleType.FIT_CENTER);
        preview.setBackground(rounded(INK));
        preview.setContentDescription("얼굴별 검출 상자와 106점 표시");
        preview.setOnClickListener(v -> {
            if (photo == null || photo.faces.length == 0) return;
            focus = focus + 1 == photo.faces.length ? -1 : focus + 1;
            updateZoom();
        });
        preview.addOnLayoutChangeListener((v, l, t, r, b, ol, ot, or, ob) -> {
            if (r - l != or - ol || b - t != ob - ot) updateZoom();
        });
        photos.addView(preview, -1, dp(224));
        photoInfo = text(photos, "", 14, INK, true);
        previewHint = text(photos, "", 13, GREEN, false);
        LinearLayout buttons = row(photos);
        sample = button(buttons, "기본 샘플", false);
        choose = button(buttons, "사진 선택", true);
        text(photos, "사진은 이 기기에서만 처리합니다.", 13, MUTED, false);
        sample.setOnClickListener(v -> showPhoto(null));
        choose.setOnClickListener(v -> {
            Intent open = new Intent(Intent.ACTION_OPEN_DOCUMENT)
                    .addCategory(Intent.CATEGORY_OPENABLE).setType("image/*");
            startActivityForResult(open, PICK_IMAGE);
        });

        LinearLayout bench = card(body);
        text(bench, "검출과 106점 성능 측정", 21, INK, true);
        text(bench, "모든 프레임에서 얼굴별 106점을 계산합니다.\n카메라 읽기와 재생 입력 준비 시간 제외", 14, MUTED, false);
        input = spinner(bench, "720 × 1280 · 1명", "720 × 1280 · 2명",
                "1080 × 1920 · 1명", "1080 × 1920 · 2명",
                "360 × 640 · 1명", "360 × 640 · 2명", "3840 × 2160 · 10명");
        edge = spinner(bench, "검출 96/80px · 자동", "검출 128px · 근거리", "검출 긴 변 160px",
                "검출 긴 변 224px", "검출 긴 변 320px", "검출 긴 변 480px");
        landmark = spinner(bench, "106점 64px · 고속", "106점 80px", "106점 112px · 근거리", "106점 WSP · 128/192px",
                "106점 192px · 컬러", "106점 256px · 기존");
        workers = spinner(bench, "CPU 1스레드", "CPU 2스레드");
        format = spinner(bench, "NV12 · 카메라", "RGBA · 읽기 완료 후");
        duration = spinner(bench, "600프레임 · 30fps · 20초+", "300프레임 · 최대 속도",
                "300프레임 · 30fps · 10초+", "3,600프레임 · 30fps · 2분+");
        measure = button(row(bench), "측정 시작", true);
        progress = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        progress.setIndeterminate(true);
        progress.setVisibility(View.GONE);
        bench.addView(progress, -1, dp(12));
        report = text(bench, "96px 모드는 가까운 얼굴이 안정적으로 잡히면 80px로 전환합니다. 작은 얼굴은 원본에서 추가로 찾습니다.", 15, INK, false);
        report.setTextIsSelectable(true);
        share = button(row(bench), "측정 JSON 공유", false);
        share.setVisibility(View.GONE);
        measure.setOnClickListener(v -> benchmark());
        share.setOnClickListener(v -> startActivity(Intent.createChooser(
                new Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_TEXT, json),
                "측정 JSON 공유")));
        text(body, "검출 크기와 106점 모델은 다음 사진과 측정부터 적용됩니다.\nSDK 메모리에는 입력 영상과 앱 화면이 포함되지 않습니다.", 13, MUTED, false);
        setContentView(scroll);
        showPhoto(null);
    }

    @Override protected void onActivityResult(int request, int status, Intent data) {
        super.onActivityResult(request, status, data);
        if (request == PICK_IMAGE && status == RESULT_OK && data != null && data.getData() != null)
            showPhoto(data.getData());
    }

    private int selectedEdge() { return EDGES[edge.getSelectedItemPosition()]; }

    private Face106.Model selectedModel() {
        return MODELS[landmark.getSelectedItemPosition()];
    }

    private void showPhoto(Uri uri) {
        int pixels = selectedEdge();
        Face106.Model model = selectedModel();
        int threads = workers.getSelectedItemPosition() + 1;
        photo = null;
        previewHint.setVisibility(View.GONE);
        preview.setImageDrawable(null);
        photoInfo.setText("얼굴을 찾고 있습니다…");
        execute(photoInfo, () -> {
            Photo detected = new Photo(this, uri, pixels, model, threads);
            return () -> {
                photo = detected;
                focus = uri == null && photo.faces.length > 0 ? 0 : -1;
                preview.setImageBitmap(photo.image);
                photoInfo.setText(photo.summary);
                updateZoom();
            };
        });
    }

    private void updateZoom() {
        if (photo == null || preview.getWidth() == 0 || preview.getHeight() == 0) return;
        previewHint.setVisibility(photo.faces.length == 0 ? View.GONE : View.VISIBLE);
        if (focus < 0) {
            preview.setScaleType(ImageView.ScaleType.FIT_CENTER);
            previewHint.setText("사진을 누르면 얼굴을 확대합니다.");
            return;
        }
        RectF face = photo.faces[focus];
        int w = preview.getWidth(), h = preview.getHeight();
        float scale = 0.73f * Math.min(w / face.width(), h / face.height());
        Matrix matrix = new Matrix();
        matrix.setScale(scale, scale);
        matrix.postTranslate(w * 0.5f - face.centerX() * scale, h * 0.5f - face.centerY() * scale);
        preview.setScaleType(ImageView.ScaleType.MATRIX);
        preview.setImageMatrix(matrix);
        previewHint.setText(focus + 1 == photo.faces.length ? "사진을 누르면 전체를 봅니다."
                : "얼굴 " + (focus + 1) + " / " + photo.faces.length + "   ·   누르면 다음 얼굴을 봅니다.");
    }

    private void benchmark() {
        int pixels = selectedEdge();
        Face106.Model model = selectedModel();
        int threads = workers.getSelectedItemPosition() + 1;
        boolean rgba = format.getSelectedItemPosition() == 1;
        int index = input.getSelectedItemPosition();
        int width = WIDTHS[index], faces = FACES[index];
        int frames = FRAMES[duration.getSelectedItemPosition()];
        int fps = duration.getSelectedItemPosition() == 1 ? 0 : 30;
        measuring = true;
        interrupted = false;
        share.setVisibility(View.GONE);
        report.setText(frames + "프레임을 처리 중입니다. 측정 중에는 이 화면을 유지해 주세요.");
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        execute(report, () -> {
            JSONObject result = replay(width, faces, pixels, frames, fps, model, threads, rgba);
            String summary = summarize(result);
            return () -> {
                if (interrupted) {
                    report.setText("측정 중 화면이 전환되었습니다. 앱을 열어 둔 채 다시 측정해 주세요.");
                    return;
                }
                report.setText(summary);
                json = result.toString();
                share.setVisibility(View.VISIBLE);
            };
        });
    }

    private JSONObject replay(int width, int faces, int pixels, int frames, int fps, Face106.Model model,
                              int threads, boolean rgba)
            throws IOException, JSONException {
        File models = Face106.prepareModels(this, model);
        File raw = File.createTempFile("replay-", ".nv12", getCacheDir());
        File output = null;
        try {
            String prefix = faces == 2 ? "duo-" : "input-";
            String sampleName = width == 3840 ? "input.nv12" : prefix + width + ".nv12";
            try (InputStream in = getAssets().open(sampleName);
                 FileOutputStream out = new FileOutputStream(raw)) {
                byte[] buffer = new byte[65536];
                int count;
                while ((count = in.read(buffer)) != -1) out.write(buffer, 0, count);
            }
            output = File.createTempFile("bench-", ".json", getCacheDir());
            Replay.measure(models, raw, output, width, pixels, frames, fps, model, threads, rgba, faces);
            try (BufferedReader reader = new BufferedReader(
                    new InputStreamReader(new FileInputStream(output), "UTF-8"))) {
                String line = reader.readLine();
                if (line == null) throw new IOException("측정 결과가 비어 있습니다.");
                return new JSONObject(line).put("device", Build.MODEL).put("android_api", Build.VERSION.SDK_INT);
            }
        } finally {
            raw.delete();
            if (output != null) output.delete();
        }
    }

    private static String summarize(JSONObject data) throws JSONException {
        JSONArray net = data.getJSONArray("network");
        JSONArray first = data.getJSONArray("first_network");
        JSONArray wall = data.getJSONArray("wall_ms");
        JSONArray lm = data.getJSONArray("landmarks_ms");
        int n = data.getInt("slots");
        return String.format(Locale.KOREA,
                "%d × %d  ·  %s\n" +
                "검출 처음 %d × %d  ·  마지막 %d × %d\n" +
                "축소 검출 %d프레임  ·  추가 검사 %d프레임\n" +
                "%s · %s · %s · CPU %d스레드\n" +
                "재생 중 앱 CPU   %.1f%%  ·  %.1f fps\n\n" +
                "호출 평균 %.2f  ·  P50 %.2f  ·  P95 %.2f ms\n" +
                "얼굴 위치 평균   %.2f ms\n" +
                "106점 평균   %.2f ms  ·  P95   %.2f ms\n" +
                "106점 첫 실행   %.3f ms  ·  측정 최대   %.3f ms\n" +
                "전원 106점 3ms 이내   %d / %d\n" +
                "106점 3ms · SDK 4MB   %s\n" +
                "첫 호출   %.2f ms  ·  최대   %.2f ms\n" +
                "%d명 전원 106점   %d / %d\n" +
                "호출 5.4ms 이내   %d / %d\n" +
                "호출 6.4ms 이내   %d / %d\n" +
                "대기 포함 5ms 이내   %d / %d\n" +
                "대기 포함 10ms 이내   %d / %d\n" +
                "SDK 메모리   %,d B",
                data.getInt("width"), data.getInt("height"),
                data.getInt("fps_target") == 0 ? "최대 속도" : "30fps",
                first.getInt(0), first.getInt(1), net.getInt(0), net.getInt(1),
                data.getInt("reduced_scan_frames"), data.getInt("extra_pass_frames"),
                data.getString("landmark_model"), data.getString("input_format"), data.getString("backend"),
                data.getInt("workers"), data.getDouble("cpu_one_core_pct"), data.getDouble("fps"),
                wall.getDouble(0), wall.getDouble(1), wall.getDouble(2), data.getJSONArray("detect_ms").getDouble(0),
                lm.getDouble(0), lm.getDouble(2), data.getDouble("first_landmarks_ms"), lm.getDouble(4),
                data.getInt("all_landmarks_within_3ms"), n,
                data.getBoolean("landmarks_3ms_and_memory_pass") ? "통과" : "미달",
                data.getDouble("first_call_ms"), wall.getDouble(4),
                data.getInt("expected_faces"), data.getInt("all_106_frames"), n,
                data.getInt("all_106_wall_within_5400us"), n,
                data.getInt("all_106_wall_within_6400us"), n,
                data.getInt("all_106_within_5ms"), n, data.getInt("all_106_within_10ms"), n,
                data.getLong("sdk_bytes"));
    }

    private interface Work { Runnable run() throws Exception; }

    private void execute(TextView status, Work work) {
        setBusy(true);
        worker.execute(() -> {
            try {
                Runnable update = work.run();
                runOnUiThread(() -> { if (!isDestroyed()) update.run(); });
            } catch (Exception | LinkageError | OutOfMemoryError ex) {
                runOnUiThread(() -> {
                    if (!isDestroyed()) status.setText("처리 실패 · " + ex.getMessage());
                });
            } finally {
                runOnUiThread(() -> {
                    if (isDestroyed()) return;
                    getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
                    measuring = false;
                    setBusy(false);
                });
            }
        });
    }

    private void setBusy(boolean busy) {
        for (View v : new View[]{sample, choose, measure, input, edge, landmark, workers, format, duration, share}) v.setEnabled(!busy);
        progress.setVisibility(busy && measuring ? View.VISIBLE : View.GONE);
        measure.setText(busy && measuring ? "측정 중…" : "측정 시작");
    }

    @Override protected void onStop() {
        if (measuring) interrupted = true;
        super.onStop();
    }

    @Override protected void onDestroy() {
        worker.shutdown();
        super.onDestroy();
    }

    private int dp(int n) { return Math.round(n * getResources().getDisplayMetrics().density); }

    private GradientDrawable rounded(int color) {
        GradientDrawable bg = new GradientDrawable();
        bg.setColor(color);
        bg.setCornerRadius(dp(12));
        return bg;
    }

    private LinearLayout column() {
        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);
        return col;
    }

    private LinearLayout card(LinearLayout parent) {
        LinearLayout col = column();
        col.setBackground(rounded(WHITE));
        col.setPadding(dp(14), dp(14), dp(14), dp(14));
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(-1, -2);
        params.topMargin = dp(16);
        parent.addView(col, params);
        return col;
    }

    private LinearLayout row(LinearLayout parent) {
        LinearLayout row = new LinearLayout(this);
        parent.addView(row, -1, -2);
        return row;
    }

    private TextView text(LinearLayout parent, String label, int size, int color, boolean bold) {
        TextView view = new TextView(this);
        view.setText(label);
        view.setTextSize(size);
        view.setTextColor(color);
        if (bold) view.setTypeface(Typeface.DEFAULT_BOLD);
        view.setLineSpacing(dp(3), 1f);
        view.setPadding(0, dp(6), 0, dp(4));
        parent.addView(view, -1, -2);
        return view;
    }

    private Button button(LinearLayout parent, String label, boolean primary) {
        Button button = new Button(this);
        button.setText(label);
        button.setTextSize(15);
        button.setAllCaps(false);
        button.setTextColor(primary ? WHITE : GREEN);
        button.setBackground(rounded(primary ? GREEN : 0xFFE1F4EF));
        button.setMinHeight(dp(48));
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(0, -2, 1);
        params.setMargins(parent.getChildCount() > 0 ? dp(10) : 0, dp(9), 0, dp(3));
        parent.addView(button, params);
        return button;
    }

    private Spinner spinner(LinearLayout parent, String... labels) {
        Spinner spinner = new Spinner(this);
        ArrayAdapter<String> options = new ArrayAdapter<>(this, android.R.layout.simple_spinner_item, labels);
        options.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        spinner.setAdapter(options);
        spinner.setMinimumHeight(dp(48));
        parent.addView(spinner, -1, -2);
        return spinner;
    }
}
