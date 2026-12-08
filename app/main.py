"""FastAPI-сервер разборщика видео с дрона.

Переменные окружения:
  MEDIA_ROOTS  — папки с исходниками через «:», напр. /media/nas:/media/mac
  DATA_DIR     — кэш анализа, превью, LUT-ы (по умолчанию ./data)
  EXPORT_DIR   — куда класть нарезку (по умолчанию $DATA_DIR/exports)
  HWACCEL      — auto | cuda | none (декодирование MP4 через NVDEC)
  PORT         — порт, на котором слушает сервер (для показа ссылки в сети)

Папки с видео и папку экспорта можно менять прямо в интерфейсе: выбор
сохраняется в $DATA_DIR/settings.json и переживает перезапуск.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import subprocess
from dataclasses import asdict, fields
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import analysis, export, luts, models
from .jobs import JobQueue

BASE = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("DATA_DIR", BASE / "data")).resolve()
SETTINGS = DATA / "settings.json"
CACHE = DATA / "cache"
THUMBS = DATA / "thumbs"
UPLOADS = Path(os.environ.get("UPLOAD_DIR", DATA / "uploads")).resolve()
LUT_DIR = Path(os.environ.get("LUT_DIR", BASE / "luts")).resolve()
HWACCEL = os.environ.get("HWACCEL", "auto")

models.MODEL_DIR = Path(os.environ.get("MODEL_DIR", DATA / "models")).resolve()
for d in (CACHE, THUMBS):
    d.mkdir(parents=True, exist_ok=True)
luts.ensure_builtin(LUT_DIR)


def _load_settings() -> dict:
    env_roots = [p for p in os.environ.get("MEDIA_ROOTS", str(BASE / "samples")).split(":") if p]
    st = {"roots": env_roots, "export_dir": os.environ.get("EXPORT_DIR", str(DATA / "exports")), "thresholds": {},
          "models": {}}
    try:
        saved = json.loads(SETTINGS.read_text())
    except (FileNotFoundError, ValueError):
        saved = {}
    # выбор из интерфейса сохраняется; папки, явно переданные run.py, важнее
    if os.environ.get("CUTMOVIE_ROOTS_FROM_ARGS"):
        saved.pop("roots", None)
    if os.environ.get("CUTMOVIE_EXPORT_FROM_ARGS"):
        saved.pop("export_dir", None)
    st.update({k: v for k, v in saved.items() if k in st})
    return st


_settings = _load_settings()
ROOTS: list[Path] = [Path(p).resolve() for p in _settings["roots"]]
EXPORTS = Path(_settings["export_dir"]).resolve()
DEFAULT_TH: dict = dict(_settings.get("thresholds") or {})   # пороги, сохранённые как стандарт
MODELS = models.ModelSettings.from_dict(_settings.get("models"))  # какие нейросети включены


def _save_settings() -> None:
    SETTINGS.write_text(json.dumps({"roots": [str(r) for r in ROOTS], "export_dir": str(EXPORTS),
                                    "thresholds": DEFAULT_TH, "models": asdict(MODELS)},
                                   ensure_ascii=False, indent=2))


def lan_urls(port: int | None = None) -> list[str]:
    """Адреса, по которым сервер доступен с других машин локальной сети."""
    port = port or int(os.environ.get("PORT", "8000"))
    ips: list[str] = []
    try:  # IP интерфейса, через который идёт маршрут наружу (пакеты не отправляются)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ips.append(s.getsockname()[0])
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.append(info[4][0])
    except OSError:
        pass
    ips = [ip for i, ip in enumerate(ips) if ip not in ips[:i] and not ip.startswith("127.")]
    urls = [f"http://{ip}:{port}" for ip in ips]
    host = socket.gethostname()
    if host and host != "localhost":
        urls.append(f"http://{host.split('.')[0]}.local:{port}")
    return urls


app = FastAPI(title="Cut Movie")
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
    segs = [s for s in a.get("segments", []) if not s.get("reject")]
    return {
        "segments": len(segs),
        "usable_s": round(sum(s["end"] - s["start"] for s in segs), 1),
        "defects_pct": {k: round(v / dur * 100) for k, v in bad.items()},
        "best_score": max((s["score"] for s in segs), default=None),
        "best_aesthetic": max((s["aesthetic"] for s in segs if "aesthetic" in s), default=None),
    }


# ---------- API ----------

@app.get("/api/config")
def config():
    return {
        "roots": [str(r) for r in ROOTS],
        "luts": luts.list_luts(LUT_DIR),
        "gpu": export.gpu_ok(),
        "codecs": list(export.CODECS),
        "codec_info": export.CODEC_INFO,
        "export_dir": str(EXPORTS),
        "lan_urls": lan_urls(),
        "upload_dir": str(UPLOADS),
        "thresholds": asdict(_thresholds(None)),
        "builtin_thresholds": asdict(analysis.Thresholds()),
        "models": asdict(MODELS),
        "default_vlm_prompt": models.DEFAULT_VLM_PROMPT,
    }


# ---------- выбор папок ----------

@app.get("/api/fs")
def fs(path: str = Query(None)):
    """Только папки — для диалога выбора. Показывает файловую систему сервера."""
    p = Path(path).expanduser().resolve() if path else Path.home()
    while not p.is_dir() and p.parent != p:  # папки ещё нет (например, экспорт) — открываем ближайшую существующую
        p = p.parent
    dirs = []
    try:
        for e in sorted(p.iterdir(), key=lambda x: x.name.lower()):
            if e.name.startswith(".") or not e.is_dir():
                continue
            try:
                n = sum(1 for x in e.iterdir() if x.suffix.lower() in VIDEO_EXT)
            except OSError:
                n = None
            dirs.append({"name": e.name, "path": str(e), "videos": n})
    except PermissionError:
        raise HTTPException(403, "нет доступа к папке")
    videos = sum(1 for x in p.iterdir() if x.suffix.lower() in VIDEO_EXT)
    shortcuts = [{"name": "Домашняя", "path": str(Path.home())}]
    for m in ("/mnt", "/media", f"/run/media/{os.environ.get('USER', '')}", "/footage"):
        if Path(m).is_dir():
            shortcuts.append({"name": m, "path": m})
    return {"path": str(p), "parent": str(p.parent) if p.parent != p else None,
            "dirs": dirs, "videos": videos, "shortcuts": shortcuts}


class FoldersReq(BaseModel):
    roots: list[str] | None = None
    export_dir: str | None = None


@app.post("/api/folders")
def set_folders(req: FoldersReq):
    global EXPORTS
    if req.roots is not None:
        new = []
        for r in req.roots:
            p = Path(r).expanduser().resolve()
            if not p.is_dir():
                raise HTTPException(400, f"папка не найдена: {r}")
            if p not in new:
                new.append(p)
        ROOTS[:] = new
    if req.export_dir:
        p = Path(req.export_dir).expanduser().resolve()
        try:
            p.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise HTTPException(400, f"не удалось создать папку экспорта: {e}")
        EXPORTS = p
    _save_settings()
    return {"roots": [str(r) for r in ROOTS], "export_dir": str(EXPORTS)}


# ---------- загрузка с устройства, где открыт браузер ----------
# Браузер не даёт сайту читать папки на Mac напрямую, поэтому файлы
# копируются на сервер: выбор папки/перетаскивание -> потоковая загрузка
# в $DATA_DIR/uploads/<имя папки>/. Докачка после обрыва поддерживается.

UPLOAD_EXT = {".mp4", ".mov", ".lrf", ".srt"}


def _clean(name: str, what: str) -> str:
    name = Path(name.replace("\\", "/")).name.strip()
    name = re.sub(r"[^\w.\- ()\[\]]+", "_", name)
    if not name or name.startswith("."):
        raise HTTPException(400, f"недопустимое имя {what}")
    return name[:180]


def _upload_target(folder: str, name: str) -> Path:
    fname = _clean(name, "файла")
    if Path(fname).suffix.lower() not in UPLOAD_EXT:
        raise HTTPException(400, f"можно загружать только MP4/MOV/LRF/SRT: {fname}")
    d = UPLOADS / _clean(folder, "папки")
    return d / fname


def _ensure_upload_root():
    if UPLOADS not in ROOTS:
        ROOTS.append(UPLOADS)
        _save_settings()


class UploadFile_(BaseModel):
    name: str
    size: int


class UploadPlanReq(BaseModel):
    folder: str
    files: list[UploadFile_]


@app.post("/api/upload/plan")
def upload_plan(req: UploadPlanReq):
    """Какие файлы ещё нужно загрузить и с какого байта продолжать."""
    out = []
    for f in req.files:
        t = _upload_target(req.folder, f.name)
        if t.exists() and t.stat().st_size == f.size:
            out.append({"name": f.name, "status": "done", "offset": f.size})
            continue
        part = t.with_name(t.name + ".part")
        off = part.stat().st_size if part.exists() and part.stat().st_size <= f.size else 0
        out.append({"name": f.name, "status": "todo", "offset": off})
    d = UPLOADS / _clean(req.folder, "папки")
    return {"dir": str(d), "files": out}


@app.put("/api/upload")
async def upload(request: Request, folder: str, name: str, total: int, offset: int = 0):
    t = _upload_target(folder, name)
    t.parent.mkdir(parents=True, exist_ok=True)
    part = t.with_name(t.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if offset and offset != have:
        raise HTTPException(409, f"смещение не совпадает: на сервере {have} байт")
    mode = "ab" if offset else "wb"
    written = offset
    with open(part, mode) as fh:
        async for chunk in request.stream():
            fh.write(chunk)
            written += len(chunk)
            if written > total:
                raise HTTPException(400, "файл больше заявленного размера")
    if written == total:
        os.replace(part, t)
        _ensure_upload_root()
        return {"done": True, "path": str(t), "dir": str(t.parent)}
    return {"done": False, "received": written}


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
    root = next((str(r) for r in ROOTS if p == r or r in p.parents), None)
    return {"path": str(p), "parent": parent, "root": root, "dirs": dirs, "clips": clips}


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
    """Встроенные пороги ← сохранённые как стандарт ← переданные в запросе."""
    th = analysis.Thresholds()
    allowed = {f.name for f in fields(th)}
    for k, v in {**DEFAULT_TH, **(d or {})}.items():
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

        ms = models.ModelSettings.from_dict(asdict(MODELS))

        def run(job, p=p, ms=ms):
            job.log.append(f"анализ {p.name}")
            res = analysis.analyze_clip(p, th, hwaccel=use_hwaccel(), models=ms, log=job.log.append)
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


class ThresholdsReq(BaseModel):
    thresholds: dict | None = None   # None — сбросить к встроенным


@app.post("/api/thresholds")
def save_thresholds(req: ThresholdsReq):
    """Сохранить пороги как стандарт для новых анализов."""
    DEFAULT_TH.clear()
    if req.thresholds:
        DEFAULT_TH.update(asdict(_thresholds(req.thresholds)))
    _save_settings()
    return {"thresholds": asdict(_thresholds(None))}


# ---------- анализ нейросетями (необязательно) ----------

@app.get("/api/models/status")
def models_status():
    return {"settings": asdict(MODELS), **models.status(MODELS)}


class ModelsReq(BaseModel):
    settings: dict | None = None   # None — сбросить к встроенным


@app.post("/api/models")
def save_models(req: ModelsReq):
    global MODELS
    MODELS = models.ModelSettings.from_dict(req.settings)
    _save_settings()
    return {"settings": asdict(MODELS), **models.status(MODELS)}


class ModelsRunReq(BaseModel):
    paths: list[str] = []
    folder: str | None = None
    stages: list[str] | None = None   # по умолчанию — включённые в настройках
    settings: dict | None = None      # настройки из интерфейса (ещё не сохранённые)


@app.post("/api/models/run")
def run_models(req: ModelsRunReq):
    """Прогнать нейросети по уже проанализированным клипам (пороги не пересчитываются).
    Непроанализированные клипы сначала проходят обычный анализ."""
    ms = models.ModelSettings.from_dict(req.settings if req.settings is not None else asdict(MODELS))
    stages = [s for s in (req.stages or ms.enabled_stages()) if s in models.STAGES]
    if not stages:
        raise HTTPException(400, "не выбрано ни одной модели")
    targets = [safe_path(x) for x in req.paths]
    if req.folder:
        f = safe_path(req.folder)
        targets += [e for e in sorted(f.iterdir()) if e.suffix.lower() in VIDEO_EXT]
    jobs = []
    for p in targets:
        if str(p) in queue.active_paths():
            continue

        def run(job, p=p):
            a = load_analysis(p)
            if not a:
                job.log.append(f"анализ {p.name}")
                a = analysis.analyze_clip(p, _thresholds(None), hwaccel=use_hwaccel(), log=job.log.append)
            th = _thresholds(a.get("thresholds"))
            analysis.run_models(p, a, ms, th, stages, log=job.log.append)
            cache_file(p).write_text(json.dumps(a))
            errs = a.get("model_errors") or {}
            if errs and all(s in errs for s in stages):
                raise RuntimeError("; ".join(f"{k}: {v}" for k, v in errs.items()))
            return summary(a)

        jobs.append(queue.submit("analyze", str(p), run).id)
    return {"jobs": jobs, "stages": stages}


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


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse(BASE / "web" / "favicon.png", media_type="image/png")


@app.on_event("startup")
def _announce():
    urls = lan_urls()
    line = "=" * 60
    print(f"\n{line}\n Cut Movie запущен. Открыть в браузере:\n   на этой машине:  http://127.0.0.1:{os.environ.get('PORT', '8000')}")
    for u in urls:
        print(f"   в локальной сети: {u}")
    print(f"{line}\n", flush=True)


app.mount("/", StaticFiles(directory=BASE / "web", html=True), name="web")
