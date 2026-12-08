"""Анализ видео нейросетями — дополнение к порогам. Всё необязательно.

Три независимых этапа, каждый включается в интерфейсе:

* clip  — CLIP: эстетическая оценка кадра 0..10 (LAION aesthetic predictor поверх
          CLIP ViT-L/14) и, если задан текстовый запрос, совпадение кадра с ним 0..100.
          Пакеты: torch, open_clip_torch.
* yolo  — YOLO (Ultralytics): какие объекты в кадре (люди, машины, лодки…). По ним
          можно требовать или запрещать классы в сегментах. Пакет: ultralytics.
* vlm   — локальная VLM через Ollama (например qwen2.5vl): описание сцены, теги и
          оценка 0..10. Медленная, поэтому смотрит только на сегменты-кандидаты,
          которые уже прошли пороги. Нужен запущенный Ollama, Python-пакеты не нужны.

Если пакета или Ollama нет — этап просто недоступен, остальной инструмент работает.
CLIP и YOLO считают кадры с частотой sample_fps (по умолчанию 1 к/с) из LRF-прокси,
результат раскладывается на ту же сетку 0.5 с, что и пороги, — ряды aesthetic,
match и objects. Флаги брака по ним ставит analysis.flag_series.
"""
from __future__ import annotations

import base64
import importlib.util
import json
import os
import subprocess
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Callable

import numpy as np

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parent.parent / "data" / "models"))

DEFAULT_VLM_PROMPT = (
    "Это кадры из одного фрагмента видео с дрона. Оцени, насколько фрагмент подходит для "
    "продажи на видеостоках: композиция, свет, интересность сюжета, отсутствие брака. "
    "Ответь JSON: description — одно-два предложения по-русски, что в кадре; "
    "tags — 3–8 коротких тегов по-английски для стока; score — оценка от 0 до 10."
)

AESTHETIC_URL = ("https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/main/"
                 "sac+logos+ava1-l14-linearMSE.pth")

STAGES = ("clip", "yolo", "vlm")


@dataclass
class ModelSettings:
    clip_enabled: bool = False
    clip_query: str = ""                 # «закат над морем»; пусто — только эстетика
    clip_model: str = "ViT-L-14"         # для эстетики нужна именно ViT-L-14 (openai)
    clip_pretrained: str = "openai"
    yolo_enabled: bool = False
    yolo_model: str = "yolo11s.pt"       # n — быстрее, m/l — точнее
    yolo_conf: float = 0.35
    vlm_enabled: bool = False
    ollama_url: str = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    vlm_model: str = "qwen2.5vl:7b"
    vlm_prompt: str = DEFAULT_VLM_PROMPT
    vlm_frames: int = 3                  # кадров на сегмент
    sample_fps: float = 1.0              # частота кадров для CLIP/YOLO

    @classmethod
    def from_dict(cls, d: dict | None) -> "ModelSettings":
        s = cls()
        for f in fields(s):
            if d and f.name in d and d[f.name] is not None:
                cur = getattr(s, f.name)
                v = d[f.name]
                if isinstance(cur, bool):
                    v = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes", "on")
                else:
                    v = type(cur)(v)
                setattr(s, f.name, v)
        if not s.ollama_url.startswith(("http://", "https://")):
            s.ollama_url = "http://" + s.ollama_url
        s.sample_fps = min(5.0, max(0.2, s.sample_fps))
        s.vlm_frames = min(6, max(1, s.vlm_frames))
        return s

    def enabled_stages(self) -> list[str]:
        return [st for st in STAGES if getattr(self, f"{st}_enabled")]


# ---------------- что установлено ----------------

def _has(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


_torch_info: dict | None = None


def torch_info() -> dict:
    global _torch_info
    if _torch_info is None:
        if not _has("torch"):
            _torch_info = {"installed": False}
        else:
            import torch
            cuda = torch.cuda.is_available()
            _torch_info = {"installed": True, "version": torch.__version__, "cuda": cuda,
                           "device": torch.cuda.get_device_name(0) if cuda else "CPU"}
    return _torch_info


def ollama_models(url: str, timeout: float = 2.0) -> list[str] | None:
    """Локальные модели Ollama или None, если Ollama не отвечает."""
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/api/tags", timeout=timeout) as r:
            return [m["name"] for m in json.load(r).get("models", [])]
    except (OSError, ValueError, KeyError):
        return None


def status(s: ModelSettings) -> dict:
    t = torch_info()
    om = ollama_models(s.ollama_url)
    return {
        "torch": t,
        "clip": {"available": t["installed"] and _has("open_clip"),
                 "missing": [p for p, m in (("torch", "torch"), ("open_clip_torch", "open_clip")) if not _has(m)]},
        "yolo": {"available": _has("ultralytics"), "missing": [] if _has("ultralytics") else ["ultralytics"]},
        "vlm": {"available": om is not None, "models": om or [],
                "has_model": om is not None and any(m == s.vlm_model or m.split(":")[0] == s.vlm_model for m in om)},
    }


# ---------------- кадры ----------------

def sample_frames(path: Path, fps: float, width: int = 640) -> tuple[list[float], list[np.ndarray]]:
    """RGB-кадры (H, W, 3) с частотой fps и их времена."""
    from .analysis import probe
    meta = probe(path)
    h = int(round(meta["height"] * width / meta["width"] / 2) * 2)
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-an", "-vf",
           f"fps={fps},scale={width}:{h}:flags=area,format=rgb24", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size = width * h * 3
    frames = []
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            frames.append(np.frombuffer(buf, np.uint8).reshape(h, width, 3))
    finally:
        proc.stdout.close()
        proc.wait()
    times = [(i + 0.5) / fps for i in range(len(frames))]
    return times, frames


def frame_jpeg(path: Path, t: float, width: int = 768) -> bytes:
    out = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", str(path), "-frames:v", "1",
                          "-vf", f"scale={width}:-2", "-q:v", "3", "-f", "image2", "-c:v", "mjpeg", "-"],
                         capture_output=True, check=False).stdout
    return out


def to_grid(times: list[float], values: list, grid: list[float], step: float, max_gap: float):
    """Каждой ячейке сетки — значение ближайшего кадра (если он не дальше max_gap)."""
    if not times:
        return [None] * len(grid)
    t = np.asarray(times)
    out = []
    for g in grid:
        c = g + step / 2
        i = int(np.argmin(np.abs(t - c)))
        out.append(values[i] if abs(t[i] - c) <= max_gap else None)
    return out


# ---------------- модели (грузятся один раз, GPU — по очереди) ----------------

_gpu_lock = threading.Lock()
_cache: dict = {}


def _device() -> str:
    return "cuda" if torch_info().get("cuda") else "cpu"


def _clip(s: ModelSettings):
    key = ("clip", s.clip_model, s.clip_pretrained)
    if key not in _cache:
        import open_clip
        import torch
        model, _, preprocess = open_clip.create_model_and_transforms(
            s.clip_model, pretrained=s.clip_pretrained or None, device=_device(),
            cache_dir=str(MODEL_DIR / "clip"))
        model.eval()
        tok = open_clip.get_tokenizer(s.clip_model)
        head = _aesthetic_head(model, torch)
        _cache[key] = (model, preprocess, tok, head)
    return _cache[key]


def _aesthetic_head(model, torch):
    """LAION improved-aesthetic-predictor (MLP на эмбеддингах ViT-L/14, 768).
    Если веса не скачались или модель другая — None, тогда оценка по промптам."""
    dim = getattr(getattr(model, "visual", None), "output_dim", None)
    if dim != 768:
        return None
    f = MODEL_DIR / "aesthetic" / "sac+logos+ava1-l14-linearMSE.pth"
    try:
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".part")
            urllib.request.urlretrieve(AESTHETIC_URL, tmp)
            os.replace(tmp, f)
        sd = torch.load(f, map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001 — нет сети/битый файл: работаем без MLP
        return None
    nn = torch.nn
    mlp = nn.Sequential(nn.Linear(768, 1024), nn.Dropout(0.2), nn.Linear(1024, 128), nn.Dropout(0.2),
                        nn.Linear(128, 64), nn.Dropout(0.1), nn.Linear(64, 16), nn.Linear(16, 1))
    mlp.load_state_dict({k.removeprefix("layers."): v for k, v in sd.items()})
    return mlp.eval().to(_device())


AESTHETIC_PROMPTS = ["a beautiful, professional aerial stock footage frame with great composition and light",
                     "an ugly, boring, badly exposed, low quality amateur photo"]


def run_clip(frames: list[np.ndarray], s: ModelSettings) -> tuple[list[float], list[float] | None]:
    """Эстетика 0..10 и (если есть запрос) совпадение с запросом 0..100 для каждого кадра."""
    import torch
    from PIL import Image
    model, preprocess, tok, head = _clip(s)
    dev = _device()
    texts = AESTHETIC_PROMPTS + ([s.clip_query.strip()] if s.clip_query.strip() else [])
    aest, match = [], []
    with _gpu_lock, torch.inference_mode():
        tf = model.encode_text(tok(texts).to(dev)).float()
        tf = tf / tf.norm(dim=-1, keepdim=True)
        for i in range(0, len(frames), 32):
            batch = torch.stack([preprocess(Image.fromarray(f)) for f in frames[i:i + 32]]).to(dev)
            emb = model.encode_image(batch).float()
            emb = emb / emb.norm(dim=-1, keepdim=True)
            sims = emb @ tf.T
            if head is not None:
                a = head(emb).squeeze(-1)
            else:
                a = (sims[:, :2] * 100).softmax(-1)[:, 0] * 10
            aest += [round(float(x), 2) for x in a.clamp(0, 10).cpu()]
            if len(texts) > 2:
                # косинус CLIP для «похожего» кадра ~0.25–0.33, для постороннего ~0.12–0.18
                m = ((sims[:, 2] - 0.15) / 0.17).clamp(0, 1) * 100
                match += [round(float(x), 1) for x in m.cpu()]
    return aest, (match if len(texts) > 2 else None)


def _yolo(s: ModelSettings):
    key = ("yolo", s.yolo_model)
    if key not in _cache:
        from ultralytics import YOLO
        name = s.yolo_model
        if "/" not in name:  # стандартные веса скачиваются в data/models/yolo
            (MODEL_DIR / "yolo").mkdir(parents=True, exist_ok=True)
            name = str(MODEL_DIR / "yolo" / name)
        _cache[key] = YOLO(name)
    return _cache[key]


def run_yolo(frames: list[np.ndarray], s: ModelSettings) -> list[dict[str, int]]:
    """Для каждого кадра: {класс: количество}."""
    model = _yolo(s)
    out = []
    with _gpu_lock:
        for i in range(0, len(frames), 16):
            # ultralytics ждёт BGR, как OpenCV
            res = model.predict([f[:, :, ::-1] for f in frames[i:i + 16]], conf=s.yolo_conf,
                                device=0 if _device() == "cuda" else "cpu", verbose=False)
            for r in res:
                counts: dict[str, int] = {}
                for c in r.boxes.cls.tolist():
                    n = r.names[int(c)]
                    counts[n] = counts.get(n, 0) + 1
                out.append(counts)
    return out


VLM_SCHEMA = {
    "type": "object",
    "properties": {"description": {"type": "string"}, "tags": {"type": "array", "items": {"type": "string"}},
                   "score": {"type": "number"}},
    "required": ["description", "tags", "score"],
}


def run_vlm(src: Path, start: float, end: float, s: ModelSettings, timeout: float = 300) -> dict:
    n = s.vlm_frames
    times = [start + (end - start) * (k + 0.5) / n for k in range(n)]
    imgs = [base64.b64encode(b).decode() for b in (frame_jpeg(src, t) for t in times) if b]
    if not imgs:
        raise RuntimeError("не удалось извлечь кадры")
    body = {"model": s.vlm_model, "stream": False, "format": VLM_SCHEMA, "options": {"temperature": 0.1},
            "messages": [{"role": "user", "content": s.vlm_prompt, "images": imgs}]}
    req = urllib.request.Request(s.ollama_url.rstrip("/") + "/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            msg = json.load(r)["message"]["content"]
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Ollama: {e.code} {e.read().decode(errors='replace')[:200]}") from None
    d = json.loads(msg)
    score = float(d.get("score") or 0)
    if score > 10:  # модель иногда отвечает по 100-балльной шкале
        score = score / 10
    return {"start": start, "end": end, "score": round(max(0.0, min(10.0, score)), 1),
            "description": str(d.get("description", "")).strip(),
            "tags": [str(t) for t in (d.get("tags") or [])][:10], "model": s.vlm_model}


# ---------------- оркестрация ----------------

def run_frame_models(src: Path, res: dict, s: ModelSettings, stages: list[str],
                     log: Callable[[str], None] = print) -> None:
    """CLIP/YOLO: добавляет в res ряды aesthetic, match, objects на сетке res['t']."""
    stages = [st for st in stages if st in ("clip", "yolo")]
    if not stages:
        return
    errors = res.setdefault("model_errors", {})
    grid, step = res["t"], res["thresholds"]["step"]
    log(f"кадры для моделей: {s.sample_fps:g} к/с")
    times, frames = sample_frames(src, s.sample_fps)
    gap = max(step, 1.0 / s.sample_fps)
    info = res.setdefault("models", {})
    if "clip" in stages:
        try:
            log("CLIP: эстетика" + (f" и запрос «{s.clip_query}»" if s.clip_query.strip() else ""))
            aest, match = run_clip(frames, s)
            res["aesthetic"] = to_grid(times, aest, grid, step, gap)
            res["match"] = to_grid(times, match, grid, step, gap) if match else None
            info["clip"] = {"model": f"{s.clip_model}/{s.clip_pretrained}", "query": s.clip_query.strip()}
            errors.pop("clip", None)
        except Exception as e:  # noqa: BLE001
            errors["clip"] = f"{type(e).__name__}: {e}"
            log(f"CLIP: ошибка {e}")
    if "yolo" in stages:
        try:
            log(f"YOLO: {s.yolo_model}")
            res["objects"] = to_grid(times, run_yolo(frames, s), grid, step, gap)
            info["yolo"] = {"model": s.yolo_model, "conf": s.yolo_conf}
            errors.pop("yolo", None)
        except Exception as e:  # noqa: BLE001
            errors["yolo"] = f"{type(e).__name__}: {e}"
            log(f"YOLO: ошибка {e}")


def run_vlm_on_segments(src: Path, res: dict, s: ModelSettings,
                        log: Callable[[str], None] = print) -> None:
    """VLM только на сегментах, прошедших пороги. Результаты — в res['vlm']."""
    errors = res.setdefault("model_errors", {})
    segs = res.get("segments") or []
    out = []
    errors.pop("vlm", None)
    for i, seg in enumerate(segs, 1):
        log(f"VLM {s.vlm_model}: сегмент {i}/{len(segs)}")
        try:
            out.append(run_vlm(src, seg["start"], seg["end"], s))
        except Exception as e:  # noqa: BLE001
            errors["vlm"] = f"{type(e).__name__}: {e}"
            log(f"VLM: ошибка {e}")
            if isinstance(e, (urllib.error.URLError, ConnectionError, TimeoutError)):
                break  # Ollama недоступна — нет смысла продолжать
    res["vlm"] = out
    res.setdefault("models", {})["vlm"] = {"model": s.vlm_model}


def parse_classes(text: str) -> set[str]:
    return {c.strip().lower() for c in (text or "").replace(";", ",").split(",") if c.strip()}


def segment_stats(S: dict, i0: int, i1: int) -> dict:
    """Средняя эстетика/совпадение и найденные объекты на участке сетки [i0, i1)."""
    out = {}
    for k in ("aesthetic", "match"):
        arr = [x for x in (S.get(k) or [])[i0:i1] if x is not None]
        if arr:
            out[k] = round(float(np.mean(arr)), 1 if k == "aesthetic" else 0)
    objs = [o for o in (S.get("objects") or [])[i0:i1] if o is not None]
    if objs:
        cnt: dict[str, int] = {}
        for o in objs:
            for k, v in o.items():
                cnt[k] = max(cnt.get(k, 0), v)
        out["objects"] = dict(sorted(cnt.items(), key=lambda kv: -kv[1]))
    return out


def match_vlm(vlm: list[dict] | None, s: float, e: float) -> dict | None:
    """Результат VLM для сегмента: тот, что перекрывает его больше чем наполовину."""
    best, best_ov = None, 0.0
    for v in vlm or []:
        ov = min(e, v["end"]) - max(s, v["start"])
        if ov > best_ov:
            best, best_ov = v, ov
    return best if best and best_ov >= 0.5 * (e - s) else None

