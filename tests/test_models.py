"""Анализ моделями без самих моделей: флаги по рядам CLIP/YOLO и VLM через поддельный Ollama.
Запуск: python -m pytest tests  (torch/ultralytics/Ollama не нужны)"""
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from app import analysis, models

HERE = Path(__file__).parent


def _series(n=40):
    th = analysis.Thresholds()
    S = {"t": [i * th.step for i in range(n)]}
    S["aesthetic"] = [3.0 if 10 <= i < 14 else 6.0 for i in range(n)]
    S["match"] = [80.0] * n
    S["objects"] = [{"person": 2} if 30 <= i < 32 else {"boat": 1} for i in range(n)]
    return S


def test_model_flags():
    S = _series()
    # пороги по моделям выключены — брака нет, один длинный сегмент с метриками моделей
    r = analysis.flag_series(S, analysis.Thresholds())
    assert not r["defects"] and r["segments"]
    seg = r["segments"][0]
    assert seg["objects"]["boat"] == 1 and 5 < seg["aesthetic"] < 6 and seg["match"] == 80

    th = analysis.Thresholds(aesthetic_min=5, objects_exclude="person", min_len=2)
    r = analysis.flag_series(S, th)
    kinds = {(d["kind"], d["start"], d["end"]) for d in r["defects"]}
    assert ("low_aesthetic", 5.0, 7.0) in kinds and ("object_excluded", 15.0, 16.0) in kinds

    r = analysis.flag_series(S, analysis.Thresholds(objects_require="car, truck"))
    assert {d["kind"] for d in r["defects"]} == {"object_missing"} and not r["segments"]


class _FakeOllama(BaseHTTPRequestHandler):
    seen: list = []

    def log_message(self, *a):
        pass

    def _send(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send({"models": [{"name": "qwen2.5vl:7b"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _FakeOllama.seen.append(body)
        n = len(_FakeOllama.seen)
        ans = {"description": "Поле с высоты", "tags": ["aerial", "field"], "score": 8 if n == 1 else 3}
        self._send({"message": {"role": "assistant", "content": json.dumps(ans)}})


def test_vlm_on_segments(tmp_path):
    subprocess.run([sys.executable, str(HERE / "make_sample.py"), str(tmp_path)], check=True)
    v = tmp_path / "DJI_20260109165824_0003_D.MP4"
    srv = HTTPServer(("127.0.0.1", 0), _FakeOllama)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        ms = models.ModelSettings(vlm_enabled=True, ollama_url=f"http://127.0.0.1:{srv.server_port}", vlm_frames=2)
        st = models.status(ms)
        assert st["vlm"]["available"] and st["vlm"]["has_model"]
        th = analysis.Thresholds(vlm_min=5)
        r = analysis.analyze_clip(v, th, models=ms)
        assert len(_FakeOllama.seen) == 2 and len(_FakeOllama.seen[0]["messages"][0]["images"]) == 2
        assert _FakeOllama.seen[0]["format"]["required"] == ["description", "tags", "score"]
        s1, s2 = r["segments"]
        assert s1["vlm"]["score"] == 8 and "reject" not in s1
        assert s2["vlm"]["score"] == 3 and s2["reject"].startswith("VLM 3")
        # пересчёт порогов сохраняет результаты VLM, не вызывая модель снова
        r.update(analysis.flag_series(r, analysis.Thresholds(vlm_min=0)))
        assert all("reject" not in s for s in r["segments"]) and r["segments"][1]["vlm"]["tags"] == ["aerial", "field"]
    finally:
        srv.shutdown()


def test_vlm_unreachable_is_not_fatal(tmp_path):
    subprocess.run([sys.executable, str(HERE / "make_sample.py"), str(tmp_path)], check=True)
    v = tmp_path / "DJI_20260109165824_0003_D.MP4"
    ms = models.ModelSettings(vlm_enabled=True, ollama_url="http://127.0.0.1:9")
    r = analysis.analyze_clip(v, models=ms)
    assert len(r["segments"]) == 2 and "vlm" in r["model_errors"]


def test_settings_from_dict():
    s = models.ModelSettings.from_dict({"clip_enabled": "true", "yolo_conf": "0.5", "ollama_url": "gpu-box:11434",
                                        "sample_fps": 50, "junk": 1})
    assert s.clip_enabled is True and s.yolo_conf == 0.5 and s.ollama_url == "http://gpu-box:11434"
    assert s.sample_fps == 5.0 and s.enabled_stages() == ["clip"]
