"""Запуск: python -m pytest tests  (нужны ffmpeg и зависимости из requirements.txt)"""
import subprocess, sys
from pathlib import Path

from app import analysis, export, srt

HERE = Path(__file__).parent


def _sample(tmp_path: Path) -> Path:
    subprocess.run([sys.executable, str(HERE / "make_sample.py"), str(tmp_path)], check=True)
    return tmp_path / "DJI_20260109165824_0003_D.MP4"


def test_srt_parse(tmp_path):
    v = _sample(tmp_path)
    s = srt.parse_srt(v.with_suffix(".SRT"))
    assert len(s) == 1200 and s[0].iso == 100 and abs(s[0].shutter - 0.001) < 1e-9
    assert s[0].color_md == "d_log_m" and s[0].rel_alt == 50.0
    tele = srt.telemetry_series(s)
    assert 4 < tele["speed"][10] < 6           # 5 м/с
    assert max(x or 0 for x in tele["course_rate"]) > 30  # разворот 45°/с


def test_analysis_and_export(tmp_path):
    v = _sample(tmp_path)
    r = analysis.analyze_clip(v)
    kinds = {d["kind"] for d in r["defects"]}
    assert {"shake", "turn", "overexposed"} <= kinds
    segs = [(s["start"], s["end"]) for s in r["segments"]]
    # два чистых участка: 0–12 и 22–34 (минус отступы)
    assert len(segs) == 2 and segs[0][0] == 0 and 10 <= segs[0][1] <= 12 and 22 <= segs[1][0] <= 24
    out = export.export_segment(v, 0, 5, tmp_path / "out", 1,
                                export.ExportOptions(lut="dlog_vivid.cube", stabilize=True),
                                Path(__file__).parent.parent / "luts")
    assert out.exists() and out.stat().st_size > 10_000
