"""FastAPI-сервер разборщика видео с дрона.

Переменные окружения:
  MEDIA_ROOTS  — папки с исходниками через «:», напр. /media/nas:/media/mac
  DATA_DIR     — кэш анализа, превью, LUT-ы (по умолчанию ./data)
  EXPORT_DIR   — куда класть нарезку (по умолчанию $DATA_DIR/exports)
  HWACCEL      — auto | cuda | none (декодирование MP4 через NVDEC)
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import asdict, fields
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import analysis, export, luts
from .jobs import JobQueue

BASE = Path(__file__).resolve().parent.parent
ROOTS = [Path(p).resolve() for p in os.environ.get("MEDIA_ROOTS", str(BASE / "samples")).split(":") if p]
DATA = Path(os.environ.get("DATA_DIR", BASE / "data")).resolve()
EXPORTS = Path(os.environ.get("EXPORT_DIR", DATA / "exports")).resolve()
CACHE = DATA / "cache"
THUMBS = DATA / "thumbs"
LUT_DIR = Path(os.environ.get("LUT_DIR", BASE / "luts")).resolve()
HWACCEL = os.environ.get("HWACCEL", "auto")

for d in (CACHE, THUMBS, EXPORTS):
    d.mkdir(parents=True, exist_ok=True)
luts.ensure_builtin(LUT_DIR)

app = FastAPI(title="Drone Review")
queue = JobQueue()
VIDEO_EXT = {".mp4", ".mov"}


# ---------- утилиты ----------

def safe_path(p: str) -> Path:
    path = Path(p).resolve()
    if not any(path == r or r in path.parents for r in ROOTS):
        raise HTTPException(403, "путь вне разрешённых папок")
    if not path.exists():
        raise HTTPException(404, "не найдено")
    return path


def cache_key(p: Path) -> str:
    st = p.stat()
    return hashlib.sha1(f"{p}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:16]


def cache_file(p: Path) -> Path:
    return CACHE / f"{cache_key(p)}.json"


def load_analysis(p: Path) -> dict | None:
    f = cache_file(p)
    if f.exists():
        return json.loads(f.read_text())
    return None


def use_hwaccel() -> bool:
    return HWACCEL == "cuda" or (HWACCEL == "auto" and export.gpu_ok())


def summary(a: dict | None) -> dict | None:
    if not a:
        return None
    dur = a["meta"]["duration"] or 1
    bad = {}
    for d in a.get("defects", []):
        bad[d["kind"]] = bad.get(d["kind"], 0) + d["end"] - d["start"]
    return {
        "segments": len(a.get("segments", [])),
        "usable_s": round(sum(s["end"] - s["start"] for s in a.get("segments", [])), 1),
        "defects_pct": {k: round(v / dur * 100) for k, v in bad.items()},
        "best_score": max((s["score"] for s in a.get("segments", [])), default=None),
    }


# ---------- API ----------

@app.get("/api/config")
def config():
    return {
        "roots": [str(r) for r in ROOTS],
        "luts": luts.list_luts(LUT_DIR),
        "gpu": export.gpu_ok(),
        "codecs": list(export.CODECS),
        "export_dir": str(EXPORTS),
        "thresholds": asdict(analysis.Thresholds()),
    }


@app.get("/api/browse")
def browse(path: str = Query(None)):
    if not path:
        return {"path": None, "parent": None, "dirs": [{"name": str(r), "path": str(r)} for r in ROOTS], "clips": []}
    p = safe_path(path)
    dirs, clips = [], []
    active = queue.active_paths()
    for e in sorted(p.iterdir(), key=lambda x: x.name.lower()):
        if e.name.startswith("."):
            continue
        if e.is_dir():
            dirs.append({"name": e.name, "path": str(e)})
        elif e.suffix.lower() in VIDEO_EXT:
            comp = analysis.find_companions(e)
            st = e.stat()
            clips.append({
                "name": e.name, "path": str(e), "size": st.st_size, "mtime": st.st_mtime,
                "has_proxy": bool(comp.proxy), "has_srt": bool(comp.srt),
                "summary": summary(load_analysis(e)),
                "analyzing": str(e) in active,
            })
    parent = str(p.parent) if p not in ROOTS else None
    return {"path": str(p), "parent": parent, "dirs": dirs, "clips": clips}


@app.get("/api/clip")
def clip(path: str):
    p = safe_path(path)
    comp = analysis.find_companions(p)
    a = load_analysis(p)
    return {
        "path": str(p), "name": p.name,
        "proxy": str(comp.proxy) if comp.proxy else None,
        "srt": str(comp.srt) if comp.srt else None,
        "meta": a["meta"] if a else analysis.probe(p),
        "analysis": a, "summary": summary(a),
    }


class AnalyzeReq(BaseModel):
    paths: list[str] = []
    folder: str | None = None
    force: bool = False
    thresholds: dict | None = None


def _thresholds(d: dict | None) -> analysis.Thresholds:
    th = analysis.Thresholds()
    allowed = {f.name for f in fields(th)}
    for k, v in (d or {}).items():
        if k in allowed:
            setattr(th, k, type(getattr(th, k))(v))
    return th


@app.post("/api/analyze")
def analyze(req: AnalyzeReq):
    targets = [safe_path(x) for x in req.paths]
    if req.folder:
        f = safe_path(req.folder)
        targets += [e for e in sorted(f.iterdir()) if e.suffix.lower() in VIDEO_EXT]
    th = _thresholds(req.thresholds)
    jobs = []
    for p in targets:
        if not req.force and load_analysis(p) and not req.thresholds:
            continue
        if str(p) in queue.active_paths():
            continue

        def run(job, p=p):
            job.log.append(f"анализ {p.name}")
            res = analysis.analyze_clip(p, th, hwaccel=use_hwaccel())
            cache_file(p).write_text(json.dumps(res))
            return summary(res)

        jobs.append(queue.submit("analyze", str(p), run).id)
    return {"jobs": jobs}


@app.post("/api/resegment")
def resegment(req: AnalyzeReq):
    """Пересчитать сегменты с новыми порогами без повторного анализа кадров
    (используются сохранённые ряды)."""
    p = safe_path(req.paths[0])
    a = load_analysis(p)
    if not a:
        raise HTTPException(409, "клип ещё не проанализирован")
    th = _thresholds({**a.get("thresholds", {}), **(req.thresholds or {})})
    a.update(analysis.flag_series(a, th))
    cache_file(p).write_text(json.dumps(a))
    return {"analysis": a, "summary": summary(a)}


class ExportReq(BaseModel):
    path: str
    segments: list[dict]
    codec: str = "h264"
    lut: str | None = None
    stabilize: bool = False
    out_dir: str | None = None


@app.post("/api/export")
def do_export(req: ExportReq):
    p = safe_path(req.path)
    if req.codec not in export.CODECS:
        raise HTTPException(400, "неизвестный кодек")
    out_dir = EXPORTS / (Path(req.out_dir).name if req.out_dir else p.parent.name)
    opt = export.ExportOptions(codec=req.codec, lut=req.lut or None, stabilize=req.stabilize)
    ids = []
    for i, seg in enumerate(req.segments, 1):
        s, e = float(seg["start"]), float(seg["end"])

        def run(job, s=s, e=e, i=i):
            out = export.export_segment(p, s, e, out_dir, i, opt, LUT_DIR, log=job.log.append)
            return {"file": str(out), "size": out.stat().st_size}

        ids.append(queue.submit("export", f"{p.name} [{s:.1f}–{e:.1f}]", run).id)
    return {"jobs": ids, "out_dir": str(out_dir)}


@app.get("/api/jobs")
def jobs():
    return queue.list()


@app.get("/api/media")
def media(path: str):
    p = safe_path(path)
    # LRF — это обычный MP4 (H.264), просто с другим расширением
    mt = "video/mp4" if p.suffix.lower() in (".mp4", ".lrf") else None
    return FileResponse(p, media_type=mt)


@app.get("/api/srt")
def srt_raw(path: str):
    p = safe_path(path)
    from . import srt as srtmod
    return srtmod.to_dict(srtmod.parse_srt(p))


@app.get("/api/thumb")
def thumb(path: str, t: float = 1.0):
    p = safe_path(path)
    comp = analysis.find_companions(p)
    src = comp.proxy or p
    out = THUMBS / f"{cache_key(p)}_{t:.1f}.jpg"
    if not out.exists():
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(t), "-i", str(src), "-frames:v", "1",
                        "-vf", "scale=320:-2", "-q:v", "4", str(out)], check=False)
    if not out.exists():
        return Response(status_code=204)
    return FileResponse(out, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})


@app.get("/api/lut/{name}")
def lut(name: str):
    p = (LUT_DIR / name).resolve()
    if p.parent != LUT_DIR or not p.exists():
        raise HTTPException(404)
    return PlainTextResponse(p.read_text())


app.mount("/", StaticFiles(directory=BASE / "web", html=True), name="web")
