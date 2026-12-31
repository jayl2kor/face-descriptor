"""Export an offline, zoomable view of the first 4K NV12 replay frame."""

import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np

from benchmark import convert
from fdsdk import Detector, Mesh
from fdsdk.fixtures import board


def export(out):
    w, h = 3840, 2160
    input_bgr, _ = board(w, h, 10, shift=(-12, 0))
    raw = convert(input_bgr, "nv12").reshape(-1, w)
    frame = (raw[:h], raw[h:])
    with (
        Detector("fast", input_long=320) as detector,
        Mesh(workers=2, detector=detector) as mesh,
    ):
        result = detector.detect(frame, 0, "nv12")
        assert result.count == result.available == 10 and all(
            f.source != 2 for f in result
        )
        faces = list(result)
        marks = mesh.predict_batch(frame, faces, 106, "nv12")
        assert all(m.count == 106 and np.isfinite(m.xy).all() for m in marks)
    # JPEG is used only for an offline preview. Coordinates are in sensor pixels.
    bgr = cv2.cvtColor(raw, cv2.COLOR_YUV2BGR_NV12)
    ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
    assert ok
    preview = base64.b64encode(encoded).decode()
    points = []
    views = []
    for f, m in sorted(zip(faces, marks), key=lambda v: (v[0].y > h / 2, v[0].x)):
        x, y, bw, bh = f.xywh
        side = max(bw, bh) * 1.40
        views.append([x + bw / 2 - side / 2, y + bh / 2 - side / 2, side, side])
        points.append(f'<g data-id="{f.id}">')
        for j, (u, v) in enumerate(m.xy):
            points.append(
                f'<circle cx="{u:.3f}" cy="{v:.3f}" r="3"><title>#{j} · {u:.2f}, {v:.2f}</title></circle>'
            )
        points.append("</g>")
    out.write_text(
        PAGE.replace("@photo@", preview)
        .replace("@points@", "".join(points))
        .replace("@boxes@", json.dumps(views))
    )


PAGE = """<!doctype html>
<html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FDSDK · 10명 106점 확인</title>
<style>
*{box-sizing:border-box}body{max-width:1240px;margin:auto;padding:clamp(12px,3vw,40px);background:#111921;color:#f3f7fa;font:16px/1.6 system-ui,sans-serif}h1{font-size:clamp(22px,4vw,34px);margin:0}p{margin:6px 0 16px;color:#bbccd9}button{background:#233241;color:#eff9ff;border:1px solid #465869;border-radius:6px;padding:8px 13px;cursor:pointer;font-size:15px}button[aria-pressed=true]{background:#83f4cc;color:#102821}nav{display:flex;gap:6px;flex-wrap:wrap;align-items:center}label{padding:0 10px;cursor:pointer}svg{margin:16px 0 0;width:100%;max-height:72vh;background:#0e1419}circle{fill:#5fffe2;stroke:#052621;stroke-width:1.25}svg.zoom circle{r:1.85;stroke-width:.65}small{display:block;color:#bbccd9}
</style>
<main>
<h1>10명 × 106점</h1>
<p>3840 × 2160 NV12  ·  검출 320 × 192  ·  첫 프레임  ·  1,060점</p>
<nav aria-label="얼굴 확대"><label><input type="checkbox" checked id="show"> 점 표시</label></nav>
<svg xmlns="http://www.w3.org/2000/svg" id="view" viewBox="0 0 3840 2160" role="img" aria-label="실제 추론 결과의 106점 좌표">
<image width="3840" height="2160" href="data:image/jpeg;base64,@photo@"/>
<g id="marks">@points@</g></svg>
<small>번호를 누르면 해당 얼굴을 확대합니다. 점에 마우스를 올리면 0부터 시작하는 점 번호와 원본 좌표가 표시됩니다.</small>
<small>같은 NASA 인물 사진을 열 곳에 배치한 속도 시험 입력입니다. 각 얼굴은 이 프레임에서 따로 추론했습니다.</small>
</main>
<script>
const boxes=[[0,0,3840,2160],...@boxes@], nav=document.querySelector('nav'), view=document.querySelector('#view');
boxes.forEach((box,i)=>{
 const b=document.createElement('button'); b.textContent=i?i:'전체';
 b.setAttribute('aria-pressed',!i);
 b.onclick=()=>{
  nav.querySelectorAll('button').forEach(x=>x.setAttribute('aria-pressed',x===b));
  view.setAttribute('viewBox',box.join(' '));view.classList.toggle('zoom',i>0);
 };
 nav.insertBefore(b,nav.querySelector('label'));
});
document.querySelector('#show').onchange=e=>document.querySelector('#marks').style.display=e.target.checked?'':'none';
</script></html>"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    cv2.setNumThreads(1)
    export(parser.parse_args().out)
