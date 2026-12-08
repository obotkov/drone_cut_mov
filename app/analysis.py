"""Анализ кадров: тряска, повороты камеры, засветы/провалы, резкость.

Идея: декодируем LRF-прокси (или сам MP4 через NVDEC) в маленькое ч/б
разрешение ~10 кадров/с, считаем глобальное движение между соседними кадрами
(Lucas–Kanade + аффинная модель), затем:
  * тряска  = высокочастотная часть траектории (сырое движение минус сглаженное);
  * поворот = сглаженная скорость панорамы/крена и её ускорение;
  * засвет  = доля «выбитых» пикселей, скачки яркости;
  * мыло    = дисперсия лапласиана относительно медианы клипа.
Всё складывается в сетку по 0.5 с вместе с SRT-телеметрией, и из «чистых»
участков нарезаются сегменты для стоков.
"""
from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass, asdict, field
from pathlib import Path

import cv2
import numpy as np

from . import models as mdl
from . import srt as srtmod


@dataclass
class Thresholds:
    step: float = 0.5               # шаг сетки, сек
    analysis_fps: float = 10.0
    analysis_width: int = 320
    shake_pct: float = 0.35         # RMS высокочастотного дрожания, % ширины кадра
    pan_pct_s: float = 12.0         # скорость горизонтальной панорамы, % ширины кадра/с
    pan_accel_pct_s2: float = 10.0  # рывок панорамы (ускорение), %/с²
    roll_deg_s: float = 4.0         # скорость вращения горизонта, °/с
    course_deg_s: float = 20.0      # поворот траектории по GPS, °/с
    gimbal_deg_s: float = 15.0      # скорость подвеса (если есть в SRT), °/с
    clip_level: int = 250           # порог «выбитого» пикселя (0..255)
    clip_frac: float = 0.02         # доля выбитых пикселей, при которой засвет
    crush_level: int = 6
    crush_frac: float = 0.40        # доля «чёрных» пикселей -> провал
    luma_jump: float = 12.0         # скачок средней яркости за шаг (0..255)
    exposure_jump_stops: float = 0.4
    blur_rel: float = 0.35          # резкость < 35% медианы клипа -> мыло
    min_len: float = 5.0            # длина сегмента для стока, сек
    max_len: float = 20.0
    trim: float = 0.5               # отступ от краёв «грязных» участков
    # пороги по моделям (0 / пусто — не использовать); см. app/models.py
    aesthetic_min: float = 0.0      # эстетика CLIP ниже — брак, 0..10
    match_min: float = 0.0          # совпадение с текстовым запросом ниже — брак, 0..100
    objects_require: str = ""       # YOLO: в кадре должен быть хотя бы один из классов
    objects_exclude: str = ""       # YOLO: в кадре не должно быть этих классов
    vlm_min: float = 0.0            # оценка VLM ниже — сегмент снимается с отбора, 0..10


def probe(path: str | Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    info = json.loads(out)
    v = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), {})
    num, den = (v.get("avg_frame_rate") or "0/1").split("/")
    fps = float(num) / float(den) if float(den) else 0.0
    return {
        "width": v.get("width"), "height": v.get("height"), "fps": fps,
        "codec": v.get("codec_name"), "pix_fmt": v.get("pix_fmt"),
        "color_transfer": v.get("color_transfer"),
        "duration": float(info.get("format", {}).get("duration") or v.get("duration") or 0),
        "size": int(info.get("format", {}).get("size") or 0),
        "bit_rate": int(info.get("format", {}).get("bit_rate") or 0),
    }


def _frames(path: Path, fps: float, width: int, hwaccel: bool):
    meta = probe(path)
    w = width
    h = int(round(meta["height"] * w / meta["width"] / 2) * 2)
    cmd = ["ffmpeg", "-v", "error"]
    if hwaccel:
        cmd += ["-hwaccel", "cuda"]
    cmd += ["-i", str(path), "-an", "-vf", f"fps={fps},scale={w}:{h}:flags=area,format=gray",
            "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size = w * h
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w)
    finally:
        proc.stdout.close()
        proc.wait()


def _global_motion(prev: np.ndarray, cur: np.ndarray) -> tuple[float, float, float]:
    """dx, dy (пиксели), da (радианы) между кадрами."""
    pts = cv2.goodFeaturesToTrack(prev, maxCorners=200, qualityLevel=0.01, minDistance=8, blockSize=7)
    if pts is not None and len(pts) >= 12:
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None, winSize=(21, 21), maxLevel=3)
        good = st.reshape(-1) == 1
        if good.sum() >= 10:
            m, _ = cv2.estimateAffinePartial2D(pts[good], nxt[good], method=cv2.RANSAC,
                                               ransacReprojThreshold=2.0)
            if m is not None:
                return float(m[0, 2]), float(m[1, 2]), float(math.atan2(m[1, 0], m[0, 0]))
    # мало текстуры (небо, вода) — фазовая корреляция
    (dx, dy), _ = cv2.phaseCorrelate(prev.astype(np.float32), cur.astype(np.float32))
    return float(dx), float(dy), 0.0


def _smooth(x: np.ndarray, win: int) -> np.ndarray:
    if len(x) < 3 or win < 2:
        return x.copy()
    win = min(win, len(x))
    k = np.ones(win) / win
    pad = win // 2
    xp = np.pad(x, (pad, win - 1 - pad), mode="edge")
    return np.convolve(xp, k, mode="valid")


def analyze_frames(path: Path, th: Thresholds, hwaccel: bool = False) -> dict:
    fps = th.analysis_fps
    dxs, dys, das, mean, clip, crush, sharp = [], [], [], [], [], [], []
    prev = None
    width = th.analysis_width
    for f in _frames(path, fps, width, hwaccel):
        mean.append(float(f.mean()))
        clip.append(float((f >= th.clip_level).mean()))
        crush.append(float((f <= th.crush_level).mean()))
        sharp.append(float(cv2.Laplacian(f, cv2.CV_32F).var()))
        if prev is None:
            dxs.append(0.0); dys.append(0.0); das.append(0.0)
        else:
            dx, dy, da = _global_motion(prev, f)
            dxs.append(dx); dys.append(dy); das.append(da)
        prev = f
    n = len(mean)
    if n == 0:
        return {"n": 0}
    dx, dy, da = map(np.asarray, (dxs, dys, das))
    # траектория камеры
    X, Y, A = np.cumsum(dx), np.cumsum(dy), np.cumsum(da)
    win = max(3, int(fps * 1.0))  # окно 1 с
    Xs, Ys, As = _smooth(X, win), _smooth(Y, win), _smooth(A, win)
    jitter = np.hypot(X - Xs, Y - Ys) / width * 100.0          # % ширины
    shake = np.sqrt(_smooth(jitter ** 2, win))                  # скользящий RMS
    vx = np.gradient(Xs) * fps / width * 100.0                 # %/с
    vy = np.gradient(Ys) * fps / width * 100.0
    # «поворот» = горизонтальная панорама (рысканье). Вертикальный поток при
    # полёте вперёд с камерой вниз — нормальная съёмка, поэтому vy не штрафуем,
    # но рывки (ускорение) считаем по обеим осям.
    pan = np.abs(vx)
    speed = np.hypot(vx, vy)
    pan_acc = np.abs(np.gradient(_smooth(speed, win))) * fps    # %/с²
    roll = np.abs(np.gradient(As)) * fps * 180 / math.pi        # °/с
    return {
        "n": n, "fps": fps,
        "t": (np.arange(n) / fps).tolist(),
        "shake": shake.tolist(), "pan": pan.tolist(), "pan_acc": pan_acc.tolist(),
        "roll": roll.tolist(), "luma": mean, "clip": clip, "crush": crush, "sharp": sharp,
    }


def _bin(values, times, grid, step, agg=np.max):
    v = np.asarray([np.nan if x is None else x for x in values], float)
    t = np.asarray(times, float)
    out = []
    for g in grid:
        m = (t >= g) & (t < g + step)
        sel = v[m]
        sel = sel[~np.isnan(sel)]
        out.append(float(agg(sel)) if len(sel) else None)
    return out


def combine(frames: dict, tele: dict | None, duration: float, th: Thresholds) -> dict:
    step = th.step
    n = int(math.ceil(duration / step))
    grid = [i * step for i in range(n)]
    S: dict[str, list] = {"t": grid}
    if frames.get("n"):
        ft = frames["t"]
        S["shake"] = _bin(frames["shake"], ft, grid, step)
        S["pan"] = _bin(frames["pan"], ft, grid, step)
        S["pan_acc"] = _bin(frames["pan_acc"], ft, grid, step)
        S["roll"] = _bin(frames["roll"], ft, grid, step)
        S["clip"] = _bin(frames["clip"], ft, grid, step)
        S["crush"] = _bin(frames["crush"], ft, grid, step)
        S["luma"] = _bin(frames["luma"], ft, grid, step, np.mean)
        S["sharp"] = _bin(frames["sharp"], ft, grid, step, np.min)
    if tele and tele.get("t"):
        tt = tele["t"]
        for k in ("speed", "course_rate", "gimbal_yaw_rate", "gimbal_pitch_rate", "exposure_jump", "iso", "climb"):
            agg = np.mean if k in ("speed", "iso", "climb") else (lambda a: np.max(np.abs(a)))
            S[k] = _bin(tele.get(k, []), tt, grid, step, agg)
    S.update(flag_series(S, th))
    return S


def flag_series(S: dict, th: Thresholds) -> dict:
    """По забиненным рядам считает флаги брака, диапазоны дефектов и сегменты.
    Вызывается и при пересчёте с новыми порогами (без повторного анализа кадров)."""
    step = th.step
    n = len(S["t"])

    def g(k, i):
        arr = S.get(k)
        return arr[i] if arr and i < len(arr) else None

    sharp_vals = [x for x in S.get("sharp", []) if x]
    sharp_med = float(np.median(sharp_vals)) if sharp_vals else None

    require = mdl.parse_classes(th.objects_require)
    exclude = mdl.parse_classes(th.objects_exclude)
    flags = []
    for i in range(n):
        f = set()
        if (g("shake", i) or 0) > th.shake_pct:
            f.add("shake")
        if ((g("pan", i) or 0) > th.pan_pct_s or (g("pan_acc", i) or 0) > th.pan_accel_pct_s2
                or (g("roll", i) or 0) > th.roll_deg_s
                or (g("course_rate", i) or 0) > th.course_deg_s
                or (g("gimbal_yaw_rate", i) or 0) > th.gimbal_deg_s
                or (g("gimbal_pitch_rate", i) or 0) > th.gimbal_deg_s):
            f.add("turn")
        if (g("clip", i) or 0) > th.clip_frac:
            f.add("overexposed")
        if (g("crush", i) or 0) > th.crush_frac:
            f.add("underexposed")
        lj = None
        if i > 0 and g("luma", i) is not None and g("luma", i - 1) is not None:
            lj = abs(g("luma", i) - g("luma", i - 1))
        if (lj or 0) > th.luma_jump or (g("exposure_jump", i) or 0) > th.exposure_jump_stops:
            f.add("exposure_jump")
        if sharp_med and g("sharp", i) is not None and g("sharp", i) < sharp_med * th.blur_rel:
            f.add("blur")
        # --- модели ---
        if th.aesthetic_min > 0 and g("aesthetic", i) is not None and g("aesthetic", i) < th.aesthetic_min:
            f.add("low_aesthetic")
        if th.match_min > 0 and g("match", i) is not None and g("match", i) < th.match_min:
            f.add("no_match")
        objs = g("objects", i)
        if objs is not None:
            names = {k.lower() for k in objs}
            if exclude & names:
                f.add("object_excluded")
            if require and not (require & names):
                f.add("object_missing")
        flags.append(sorted(f))
    return {
        "flags": flags,
        "segments": find_segments({**S, "flags": flags}, th),
        "defects": defect_ranges(flags, step),
        "thresholds": asdict(th),
    }


def defect_ranges(flags: list[list[str]], step: float) -> list[dict]:
    out: list[dict] = []
    kinds = {k for f in flags for k in f}
    for kind in sorted(kinds):
        start = None
        for i, f in enumerate(flags + [[]]):
            if kind in f and start is None:
                start = i
            elif kind not in f and start is not None:
                out.append({"kind": kind, "start": start * step, "end": i * step})
                start = None
    return sorted(out, key=lambda d: d["start"])


def find_segments(S: dict, th: Thresholds) -> list[dict]:
    step, flags = th.step, S["flags"]
    n = len(flags)
    good = [not f for f in flags]
    runs, i = [], 0
    while i < n:
        if good[i]:
            j = i
            while j < n and good[j]:
                j += 1
            runs.append((i * step, j * step))
            i = j
        else:
            i += 1
    segs = []
    for a, b in runs:
        a2 = a + (th.trim if a > 0 else 0)
        b2 = b - (th.trim if b < n * step else 0)
        length = b2 - a2
        if length < th.min_len:
            continue
        parts = max(1, math.ceil(length / th.max_len))
        plen = length / parts
        for p in range(parts):
            s, e = a2 + p * plen, a2 + (p + 1) * plen
            seg = {"start": round(s, 2), "end": round(e, 2), "score": _score(S, s, e, th)}
            i0 = int(s / step)
            seg.update(mdl.segment_stats(S, i0, max(i0 + 1, int(e / step))))
            v = mdl.match_vlm(S.get("vlm"), s, e)
            if v:
                seg["vlm"] = {k: v[k] for k in ("score", "description", "tags")}
                if th.vlm_min > 0 and v["score"] < th.vlm_min:
                    seg["reject"] = f"VLM {v['score']:g}/10 < {th.vlm_min:g}"
            segs.append(seg)
    return segs


def _score(S, s, e, th) -> float:
    """0..100: чем ровнее и стабильнее, тем выше."""
    i0, i1 = int(s / th.step), max(int(s / th.step) + 1, int(e / th.step))

    def mean(k):
        arr = [x for x in (S.get(k) or [])[i0:i1] if x is not None]
        return float(np.mean(arr)) if arr else 0.0

    def std(k):
        arr = [x for x in (S.get(k) or [])[i0:i1] if x is not None]
        return float(np.std(arr)) if arr else 0.0

    penalty = (mean("shake") / th.shake_pct) * 35 + (std("pan") / th.pan_pct_s) * 35 \
        + (mean("roll") / th.roll_deg_s) * 15 + (mean("clip") / th.clip_frac) * 15
    return round(max(0.0, 100.0 - penalty), 1)


@dataclass
class ClipFiles:
    video: Path
    proxy: Path | None = None
    srt: Path | None = None


def find_companions(video: Path) -> ClipFiles:
    stem = video.with_suffix("")
    def pick(*exts):
        for e in exts:
            p = stem.with_suffix(e)
            if p.exists():
                return p
        return None
    return ClipFiles(video=video, proxy=pick(".LRF", ".lrf"), srt=pick(".SRT", ".srt"))


def analyze_clip(video: Path, th: Thresholds | None = None, hwaccel: bool = False,
                 use_proxy: bool = True, models: "mdl.ModelSettings | None" = None,
                 log=print) -> dict:
    th = th or Thresholds()
    files = find_companions(video)
    meta = probe(video)
    src = files.proxy if (use_proxy and files.proxy) else video
    frames = analyze_frames(src, th, hwaccel=hwaccel and src == video)
    tele = None
    if files.srt:
        tele = srtmod.telemetry_series(srtmod.parse_srt(files.srt), th.step)
    res = combine(frames, tele, meta["duration"], th)
    res["meta"] = meta
    res["analyzed_from"] = src.name
    res["color_md"] = (tele or {}).get("color_md")
    res["track"] = (tele or {}).get("track", [])
    if models and models.enabled_stages():
        run_models(video, res, models, th, models.enabled_stages(), log=log)
    return res


def run_models(video: Path, res: dict, models: "mdl.ModelSettings", th: Thresholds,
               stages: list[str], log=print) -> dict:
    """Нейросети поверх уже посчитанных порогов: CLIP/YOLO дают ряды и флаги,
    затем VLM оценивает получившиеся сегменты-кандидаты."""
    files = find_companions(video)
    src = files.proxy or video
    mdl.run_frame_models(src, res, models, stages, log=log)
    res.update(flag_series(res, th))
    if "vlm" in stages:
        mdl.run_vlm_on_segments(src, res, models, log=log)
        res.update(flag_series(res, th))
    return res
