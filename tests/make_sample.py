"""Генерирует синтетический «полёт» с известными участками для проверки анализа:
 0–12 с ровно, 12–18 тряска, 18–22 резкий поворот, 22–34 ровно, 34–40 засвет.
Создаёт DJI_..._D.MP4, .LRF и .SRT в указанной папке."""
import math, subprocess, sys
from pathlib import Path
import cv2, numpy as np

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
stem = out / "DJI_20260109165824_0003_D"
rng = np.random.default_rng(1)
img = (rng.random((800, 3200)) * 255).astype(np.uint8)
img = cv2.GaussianBlur(img, (0, 0), 3)
img = cv2.cvtColor(cv2.normalize(img, None, 40, 200, cv2.NORM_MINMAX), cv2.COLOR_GRAY2BGR)
for _ in range(400):
    c = tuple(int(x) for x in rng.integers(30, 220, 3))
    cv2.circle(img, (int(rng.integers(0, 3200)), int(rng.integers(0, 800))), int(rng.integers(5, 40)), c, -1)
cv2.imwrite(str(out / "_bg.png"), img)

X = ("if(lt(t,18),100+20*t,if(lt(t,22),460+300*(t-18),1660+20*(t-22)))"
     "+if(between(t,12,18),9*sin(t*37)+7*sin(t*53),0)")
Y = "130+if(between(t,12,18),8*sin(t*41)+5*sin(t*29),0)"
vf = (f"crop=960:540:x='{X}':y='{Y}',eq=brightness='if(gt(t,34),0.55,0)':eval=frame,format=yuv420p")
subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-framerate", "30", "-i", str(out / "_bg.png"),
                "-t", "40", "-vf", vf, "-c:v", "libx264", "-crf", "20", f"{stem}.MP4"], check=True)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", f"{stem}.MP4", "-vf", "scale=480:-2",
                "-c:v", "libx264", "-crf", "26", "-f", "mp4", f"{stem}.LRF"], check=True)
(out / "_bg.png").unlink()

lat, lon, course = 55.75, 37.61, 0.0
lines = []
fps = 30
for i in range(40 * fps):
    t = i / fps
    if 18 <= t < 22:
        course += 45 / fps          # 45°/с — резкий разворот
    d = 5.0 / fps
    lat += d * math.cos(math.radians(course)) / 111320
    lon += d * math.sin(math.radians(course)) / (111320 * math.cos(math.radians(lat)))
    iso, sh = (100, 1000) if t < 34 else (100, 250)
    def ts(x):
        ms = int(round(x * 1000)); return f"{ms//3600000:02d}:{ms//60000%60:02d}:{ms//1000%60:02d},{ms%1000:03d}"
    lines.append(f"{i+1}\n{ts(t)} --> {ts(t+1/fps)}\n<font size=\"28\">FrameCnt: {i+1}, DiffTime: 33ms\n"
                 f"2026-01-09 16:58:{24+int(t):02d}.{int(t*1000)%1000:03d}\n"
                 f"[iso: {iso}] [shutter: 1/{sh}.0] [fnum: 1.7] [ev: 0] [color_md: d_log_m] [focal_len: 24.00] "
                 f"[latitude: {lat:.6f}] [longitude: {lon:.6f}] [rel_alt: 50.000 abs_alt: 210.000] [ct: 5500] </font>\n")
Path(f"{stem}.SRT").write_text("\n".join(lines))
print("ok", stem)
