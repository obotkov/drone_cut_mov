"""Экспорт сегментов для фотостоков через ffmpeg (NVDEC/NVENC, если есть GPU).

Требования стоков (Shutterstock, Adobe Stock, Pond5 и т.п.) в общих чертах:
  * чистый клип без оверлеев, логотипов и звука (у дрона звука и так нет);
  * 5–60 с, обычно оптимально 10–20 с;
  * исходное разрешение (4K приветствуется), постоянный fps;
  * MOV/MP4: H.264/HEVC с высоким битрейтом или ProRes.
Метаданные (GPS, серийники) по умолчанию вычищаются.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


@lru_cache
def encoders() -> set[str]:
    try:
        out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return set()
    return {line.split()[1] for line in out.splitlines() if line.startswith(" V")}


@lru_cache
def gpu_ok() -> bool:
    """Проверяем, что NVENC реально работает (а не просто вкомпилирован)."""
    if "h264_nvenc" not in encoders():
        return False
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=256x256:d=0.1",
         "-c:v", "h264_nvenc", "-f", "null", "-"], capture_output=True)
    return r.returncode == 0


CODECS = {
    # имя в UI: (расширение, аргументы GPU, аргументы CPU-фолбэка)
    "h264": (".mp4",
             ["-c:v", "h264_nvenc", "-preset", "p7", "-tune", "hq", "-rc", "vbr", "-cq", "17",
              "-b:v", "0", "-maxrate", "150M", "-bufsize", "300M", "-profile:v", "high", "-pix_fmt", "yuv420p"],
             ["-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p"]),
    "hevc10": (".mov",
               ["-c:v", "hevc_nvenc", "-preset", "p7", "-tune", "hq", "-rc", "vbr", "-cq", "18",
                "-b:v", "0", "-profile:v", "main10", "-pix_fmt", "p010le", "-tag:v", "hvc1"],
               ["-c:v", "libx265", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p10le", "-tag:v", "hvc1"]),
    "prores": (".mov",
               ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le", "-vendor", "apl0"],
               ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le", "-vendor", "apl0"]),
}


# Описание выходного формата для интерфейса (что получится на выходе)
CODEC_INFO = {
    "h264": {"label": "H.264 MP4", "container": "MP4", "ext": ".mp4", "codec": "H.264 High",
             "bit_depth": "8 бит, 4:2:0", "quality": "VBR, CQ 17 (до 150 Мбит/с)",
             "gpu": "NVENC", "cpu": "libx264 CRF 16", "note": "Принимают все стоки, самый совместимый"},
    "hevc10": {"label": "HEVC 10-bit MOV", "container": "MOV", "ext": ".mov", "codec": "H.265 Main10",
               "bit_depth": "10 бит, 4:2:0", "quality": "VBR, CQ 18",
               "gpu": "NVENC", "cpu": "libx265 CRF 18", "note": "Сохраняет 10 бит лога, файлы меньше"},
    "prores": {"label": "ProRes 422 HQ", "container": "MOV", "ext": ".mov", "codec": "Apple ProRes 422 HQ",
               "bit_depth": "10 бит, 4:2:2", "quality": "≈ 700–900 Мбит/с для 4K",
               "gpu": None, "cpu": "prores_ks", "note": "Максимальное качество, очень большие файлы"},
}


@dataclass
class ExportOptions:
    codec: str = "h264"
    lut: str | None = None        # имя .cube в папке luts
    stabilize: bool = False
    stab_smoothing: int = 20
    strip_metadata: bool = True


def _esc(p: Path) -> str:
    # экранирование пути для фильтров ffmpeg
    return str(p).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def export_segment(src: Path, start: float, end: float, out_dir: Path, idx: int,
                   opt: ExportOptions, lut_dir: Path, log=print) -> Path:
    ext, gpu_args, cpu_args = CODECS[opt.codec]
    use_gpu = gpu_ok()
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "_".join(t for t, on in (("stab", opt.stabilize), ("lut", bool(opt.lut))) if on)
    out = out_dir / f"{src.stem}_{idx:02d}_{start:06.1f}-{end:06.1f}{'_' + tag if tag else ''}{ext}"
    dur = end - start
    hw = ["-hwaccel", "cuda"] if use_gpu else []

    filters: list[str] = []
    tmp = Path(tempfile.mkdtemp(prefix="stab_"))
    try:
        if opt.stabilize:
            trf = tmp / "t.trf"
            log(f"стабилизация: анализ {src.name} {start:.1f}-{end:.1f}")
            subprocess.run(
                ["ffmpeg", "-v", "error", *hw, "-ss", f"{start:.3f}", "-i", str(src), "-t", f"{dur:.3f}",
                 "-an", "-vf", f"vidstabdetect=shakiness=6:accuracy=15:result='{_esc(trf)}'",
                 "-f", "null", "-"], check=True)
            filters.append(f"vidstabtransform=input='{_esc(trf)}':smoothing={opt.stab_smoothing}"
                           f":optzoom=1:zoomspeed=0.2:interpol=bicubic")
            filters.append("unsharp=5:5:0.6:3:3:0.0")
        if opt.lut:
            lut_path = (lut_dir / opt.lut).resolve()
            if lut_path.parent != lut_dir.resolve() or not lut_path.exists():
                raise ValueError(f"LUT не найден: {opt.lut}")
            filters.append(f"lut3d=file='{_esc(lut_path)}':interp=tetrahedral")

        cmd = ["ffmpeg", "-y", "-v", "error", "-stats", *hw, "-ss", f"{start:.3f}", "-i", str(src),
               "-t", f"{dur:.3f}", "-map", "0:v:0", "-an", "-sn", "-dn"]
        if filters:
            cmd += ["-vf", ",".join(filters)]
        cmd += gpu_args if use_gpu else cpu_args
        if opt.strip_metadata:
            cmd += ["-map_metadata", "-1", "-map_chapters", "-1"]
        cmd += ["-movflags", "+faststart", str(out)]
        log(" ".join(cmd))
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 and use_gpu:
            # например, NVENC занят или формат не поддержан — пробуем на CPU
            log("GPU-кодирование не удалось, повтор на CPU: " + r.stderr[-400:])
            cmd = [c for c in cmd if c not in ("-hwaccel", "cuda")]
            i = cmd.index(gpu_args[0])
            cmd[i:i + len(gpu_args)] = cpu_args
            r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-1500:])
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
