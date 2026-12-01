"""Парсер DJI .SRT телеметрии.

DJI пишет по одному блоку на кадр (или на несколько кадров), например:

    1
    00:00:00,000 --> 00:00:00,033
    <font size="28">FrameCnt: 1, DiffTime: 33ms
    2026-01-09 16:58:24.512
    [iso: 100] [shutter: 1/1000.0] [fnum: 1.7] [ev: 0] [color_md: d_log_m]
    [focal_len: 24.00] [latitude: 55.751244] [longitude: 37.618423]
    [rel_alt: 50.300 abs_alt: 210.120] [ct: 5500] </font>

Модели отличаются набором полей (у некоторых есть gb_yaw/gb_pitch/gb_roll,
у других только GPS), поэтому парсер «всеядный»: вытаскивает все пары key: value.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path

_TIME_RE = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")
_TAG_RE = re.compile(r"<[^>]+>")
_BRACKET_RE = re.compile(r"\[([^\]]*)\]")
_KV_RE = re.compile(r"([A-Za-z_]+)\s*[:=]\s*([-+]?[\d./]+|[A-Za-z_][\w-]*)")
_FRAMECNT_RE = re.compile(r"FrameCnt\s*:\s*(\d+)")
# Старый формат (Mavic Pro/Mini 1): GPS(37.6,55.7,50) BAROMETER:50.3 ...
_OLD_GPS_RE = re.compile(r"GPS\s*\(\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)")

NUMERIC = {
    "iso", "fnum", "ev", "focal_len", "latitude", "longitude", "rel_alt", "abs_alt",
    "ct", "gb_yaw", "gb_pitch", "gb_roll", "dzoom_ratio", "drone_speedx", "drone_speedy",
    "drone_speedz", "drone_yaw", "drone_pitch", "drone_roll",
}


def _ts(h, m, s, ms) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")[:3]) / 1000.0


def _shutter(v: str) -> float | None:
    """'1/1000.0' -> 0.001 сек."""
    try:
        if "/" in v:
            a, b = v.split("/", 1)
            return float(a) / float(b)
        return float(v)
    except (ValueError, ZeroDivisionError):
        return None


@dataclass
class Sample:
    t: float                      # секунда от начала клипа
    frame: int | None = None
    iso: float | None = None
    shutter: float | None = None  # выдержка, сек
    fnum: float | None = None
    ev: float | None = None
    color_md: str | None = None
    lat: float | None = None
    lon: float | None = None
    rel_alt: float | None = None
    gb_yaw: float | None = None
    gb_pitch: float | None = None
    gb_roll: float | None = None
    extra: dict = field(default_factory=dict)


def parse_srt(path: str | Path) -> list[Sample]:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    blocks = re.split(r"\r?\n\s*\r?\n", text.strip())
    out: list[Sample] = []
    for block in blocks:
        m = _TIME_RE.search(block)
        if not m:
            continue
        t = _ts(*m.groups()[:4])
        body = _TAG_RE.sub(" ", block[m.end():])
        s = Sample(t=t)
        fc = _FRAMECNT_RE.search(body)
        if fc:
            s.frame = int(fc.group(1))
        kv: dict[str, str] = {}
        for br in _BRACKET_RE.findall(body):
            for k, v in _KV_RE.findall(br):
                kv[k.lower()] = v
        og = _OLD_GPS_RE.search(body)
        if og and "latitude" not in kv:
            kv["longitude"], kv["latitude"] = og.group(1), og.group(2)
        for k, v in kv.items():
            if k == "shutter":
                s.shutter = _shutter(v)
            elif k == "color_md":
                s.color_md = v
            elif k in NUMERIC:
                try:
                    fv = float(v)
                except ValueError:
                    continue
                target = {"latitude": "lat", "longitude": "lon"}.get(k, k)
                if hasattr(s, target):
                    setattr(s, target, fv)
                else:
                    s.extra[k] = fv
            else:
                s.extra[k] = v
        out.append(s)
    out.sort(key=lambda x: x.t)
    return out


def _haversine(lat1, lon1, lat2, lon2) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _bearing(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    x = math.sin(dl) * math.cos(p2)
    y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(x, y)) + 360) % 360


def _angdiff(a: float, b: float) -> float:
    return (b - a + 540) % 360 - 180


def telemetry_series(samples: list[Sample], step: float = 0.5) -> dict:
    """Ресемплирует телеметрию в равномерную сетку с шагом `step` секунд.

    Возвращает dict массивов: t, speed (м/с), climb (м/с), course_rate (°/с,
    поворот траектории по GPS), gimbal_yaw_rate / gimbal_pitch_rate (°/с, если
    есть), iso, shutter, ev, exposure_jump (|Δ EV-эквивалента| за шаг).
    """
    if not samples:
        return {"t": []}
    dur = samples[-1].t
    n = int(dur / step) + 1
    grid = [i * step for i in range(n)]

    # для каждого узла сетки — ближайший сэмпл (сэмплы почти всегда идут по кадрам)
    idx, j = [], 0
    for g in grid:
        while j + 1 < len(samples) and samples[j + 1].t <= g:
            j += 1
        idx.append(j)
    pick = [samples[i] for i in idx]

    def rate(vals, wrap=False):
        r = [None] * n
        for i in range(1, n):
            a, b = vals[i - 1], vals[i]
            if a is None or b is None:
                continue
            d = _angdiff(a, b) if wrap else (b - a)
            r[i] = d / step
        if n > 1:
            r[0] = r[1]
        return r

    speed, course = [None] * n, [None] * n
    for i in range(1, n):
        a, b = pick[i - 1], pick[i]
        if None in (a.lat, a.lon, b.lat, b.lon) or (a.lat == 0 and a.lon == 0):
            continue
        d = _haversine(a.lat, a.lon, b.lat, b.lon)
        speed[i] = d / step
        if d > 0.3:  # курс по GPS имеет смысл только в движении
            course[i] = _bearing(a.lat, a.lon, b.lat, b.lon)
    # заполняем дыры курса предыдущим значением
    last = None
    for i in range(n):
        if course[i] is None:
            course[i] = last
        else:
            last = course[i]
    if n > 1:
        speed[0] = speed[1]

    def ev_equiv(s: Sample):
        # «яркость экспозиции» в стопах: log2(ISO * shutter) (+ EV-компенсация)
        if s.iso and s.shutter:
            return math.log2(s.iso * s.shutter) + (s.ev or 0) / 1.0
        return None

    eq = [ev_equiv(s) for s in pick]
    exp_jump = [None] * n
    for i in range(1, n):
        if eq[i] is not None and eq[i - 1] is not None:
            exp_jump[i] = abs(eq[i] - eq[i - 1])

    return {
        "t": grid,
        "speed": speed,
        "climb": rate([s.rel_alt for s in pick]),
        "course_rate": rate(course, wrap=True),
        "gimbal_yaw_rate": rate([s.gb_yaw for s in pick], wrap=True),
        "gimbal_pitch_rate": rate([s.gb_pitch for s in pick]),
        "iso": [s.iso for s in pick],
        "shutter": [s.shutter for s in pick],
        "ev": [s.ev for s in pick],
        "exposure_jump": exp_jump,
        "color_md": next((s.color_md for s in samples if s.color_md), None),
        "track": [[s.lat, s.lon] for s in pick[:: max(1, int(1 / step))] if s.lat and s.lon],
    }


def to_dict(samples: list[Sample]) -> list[dict]:
    return [asdict(s) for s in samples]
