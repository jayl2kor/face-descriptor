package org.fdsdk;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.Matrix;
import android.graphics.Paint;
import android.graphics.RectF;
import android.media.ExifInterface;
import android.net.Uri;

import java.io.IOException;
import java.io.InputStream;

final class Photo {
    final Bitmap image;
    final String summary;
    final RectF[] faces;

    Photo(Context context, Uri uri, int edge, Face106.Model model, int workers) throws IOException {
        Bitmap source = decode(context, uri);
        Face106.Result result = new Face106.Result();
        try (Face106 sdk = Face106.open(context, edge, model, workers)) {
            sdk.detect(source, result);
        }
        image = source.isMutable() ? source : source.copy(Bitmap.Config.ARGB_8888, true);
        image.setDensity(Bitmap.DENSITY_NONE);
        faces = new RectF[result.size()];
        Canvas canvas = new Canvas(image);
        Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        int complete = 0;
        for (int i = 0; i < result.size(); i++) {
            int offset = i * 5;
            float x = result.boxes[offset], y = result.boxes[offset + 1];
            float w = result.boxes[offset + 2], h = result.boxes[offset + 3];
            faces[i] = new RectF(x, y, x + w, y + h);
            float radius = Math.max(1f, Math.min(w, h) * 0.011f);
            paint.setStyle(Paint.Style.STROKE);
            paint.setStrokeWidth(radius);
            paint.setColor(0xD7B1FFDF);
            canvas.drawRect(faces[i], paint);
            if (result.pointCount(i) != Face106.POINTS) continue;
            complete++;
            paint.setStyle(Paint.Style.FILL);
            for (int j = 0; j < Face106.POINTS; ++j) {
                int p = (i * Face106.POINTS + j) * 2;
                paint.setColor(0xDD072927);
                canvas.drawCircle(result.xy[p], result.xy[p + 1], radius * 1.55f, paint);
                paint.setColor(0xFF6EFFCA);
                canvas.drawCircle(result.xy[p], result.xy[p + 1], radius, paint);
            }
        }
        summary = "검출 " + result.size() + "명   ·   106점 완료 " + complete + "명   ·   " + edge + "px"
                + (result.available() > result.size() ? "\n얼굴이 많아 상위 10명만 표시합니다." : "");
    }

    private static InputStream open(Context context, Uri uri) throws IOException {
        InputStream stream = uri == null ? context.getAssets().open("astronaut.png")
                : context.getContentResolver().openInputStream(uri);
        if (stream == null) throw new IOException("사진을 열 수 없습니다.");
        return stream;
    }

    private static Bitmap decode(Context context, Uri uri) throws IOException {
        BitmapFactory.Options opts = new BitmapFactory.Options();
        opts.inJustDecodeBounds = true;
        try (InputStream in = open(context, uri)) {
            BitmapFactory.decodeStream(in, null, opts);
        }
        if (opts.outWidth < 128 || opts.outHeight < 128)
            throw new IOException("가로와 세로가 128px 이상인 사진을 선택해 주세요.");
        opts.inJustDecodeBounds = false;
        opts.inSampleSize = 1;
        opts.inMutable = true;
        opts.inPreferredConfig = Bitmap.Config.ARGB_8888;
        while (Math.max(opts.outWidth, opts.outHeight) / opts.inSampleSize > 2048)
            opts.inSampleSize *= 2;
        Bitmap bitmap;
        try (InputStream in = open(context, uri)) {
            bitmap = BitmapFactory.decodeStream(in, null, opts);
        }
        if (bitmap == null) throw new IOException("사진을 읽을 수 없습니다.");
        if (uri == null) return bitmap;
        Matrix matrix = new Matrix();
        try (InputStream in = open(context, uri)) {
            int orientation = new ExifInterface(in).getAttributeInt(ExifInterface.TAG_ORIENTATION, 1);
            switch (orientation) {
                case ExifInterface.ORIENTATION_FLIP_HORIZONTAL: matrix.setScale(-1, 1); break;
                case ExifInterface.ORIENTATION_ROTATE_180: matrix.setRotate(180); break;
                case ExifInterface.ORIENTATION_FLIP_VERTICAL: matrix.setScale(1, -1); break;
                case ExifInterface.ORIENTATION_TRANSPOSE:
                    matrix.setRotate(90); matrix.postScale(-1, 1); break;
                case ExifInterface.ORIENTATION_ROTATE_90: matrix.setRotate(90); break;
                case ExifInterface.ORIENTATION_TRANSVERSE:
                    matrix.setRotate(270); matrix.postScale(-1, 1); break;
                case ExifInterface.ORIENTATION_ROTATE_270: matrix.setRotate(270); break;
                default: return bitmap;
            }
        } catch (IOException missingExif) {
            return bitmap;
        }
        return Bitmap.createBitmap(bitmap, 0, 0, bitmap.getWidth(), bitmap.getHeight(), matrix, true);
    }
}
