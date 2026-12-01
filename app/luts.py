"""Работа с .cube LUT-ами и генерация встроенных «сочных» профилей.

Встроенные LUT — аппроксимация, не официальная конверсия DJI. Для точной
D-Log M → Rec.709 положите официальный LUT DJI (скачивается на сайте DJI для
вашей модели) в папку luts/ — он появится в интерфейсе автоматически.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _write_cube(path: Path, title: str, fn, size: int = 33) -> None:
    r = np.linspace(0, 1, size)
    # порядок .cube: R меняется быстрее всего
    B, G, R = np.meshgrid(r, r, r, indexing="ij")
    rgb = np.stack([R, G, B], axis=-1).reshape(-1, 3)
    out = np.clip(fn(rgb), 0, 1)
    with open(path, "w") as f:
        f.write(f'TITLE "{title}"\nLUT_3D_SIZE {size}\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1\n')
        for row in out:
            f.write(f"{row[0]:.6f} {row[1]:.6f} {row[2]:.6f}\n")


def _luma(rgb):
    return (rgb @ np.array([0.2126, 0.7152, 0.0722]))[:, None]


def _saturate(rgb, k):
    y = _luma(rgb)
    return y + (rgb - y) * k


def _scurve(x, contrast, pivot=0.45):
    # гладкая S-кривая через логистическую функцию, нормированная в [0,1]
    f = lambda v: 1 / (1 + np.exp(-contrast * (v - pivot)))
    return (f(x) - f(0)) / (f(1) - f(0))


def log_to_vivid(rgb):
    """Плоский D-Log/D-Log M -> контрастная насыщенная картинка."""
    # 1) «раскрываем» лог: убираем приподнятые тени и подтягиваем света
    x = np.clip((rgb - 0.09) / (0.86 - 0.09), 0, 1)
    x = x ** 1.25
    # 2) контраст
    x = _scurve(x, 6.5, 0.42)
    # 3) сочность (сильнее в средне-насыщенных, слабее в уже ярких)
    y = _luma(x)
    sat = np.abs(x - y).max(axis=1, keepdims=True)
    x = y + (x - y) * (1.55 - 0.5 * sat)
    # 4) лёгкое тепло
    return x * np.array([1.02, 1.0, 0.97])


def normal_punchy(rgb):
    """Для обычного (не лог) профиля: умеренный контраст + насыщенность."""
    x = _scurve(rgb, 4.0, 0.5)
    x = 0.6 * x + 0.4 * rgb
    return _saturate(x, 1.25)


BUILTIN = {
    "dlog_vivid.cube": ("D-Log -> Vivid (approx)", log_to_vivid),
    "normal_punchy.cube": ("Normal -> Punchy", normal_punchy),
}


def ensure_builtin(lut_dir: Path) -> None:
    lut_dir.mkdir(parents=True, exist_ok=True)
    for name, (title, fn) in BUILTIN.items():
        p = lut_dir / name
        if not p.exists():
            _write_cube(p, title, fn)


def list_luts(lut_dir: Path) -> list[str]:
    return sorted(p.name for p in lut_dir.glob("*.cube"))


if __name__ == "__main__":
    import sys
    ensure_builtin(Path(sys.argv[1] if len(sys.argv) > 1 else "luts"))
