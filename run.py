#!/usr/bin/env python3
"""Запуск Cut Movie без Docker.

    python3 run.py                       # видео из ~/Videos, порт 8000
    python3 run.py ~/Videos /mnt/nas     # несколько папок с видео
    python3 run.py --port 9000 --local   # только для этой машины

По умолчанию сервер слушает все сетевые интерфейсы (0.0.0.0), чтобы его можно
было открыть с Mac или другого компьютера в той же сети; ссылки печатаются при
старте и показываются в шапке интерфейса. Папки можно поменять и в интерфейсе.
"""
import argparse
import os
from pathlib import Path

import uvicorn

ap = argparse.ArgumentParser(description="Cut Movie — разбор видео с дрона")
ap.add_argument("folders", nargs="*", help="папки с видео (по умолчанию ~/Videos)")
ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
ap.add_argument("--local", action="store_true", help="слушать только 127.0.0.1 (не открывать в сеть)")
ap.add_argument("--export", help="папка для готовых роликов")
args = ap.parse_args()

os.environ["PORT"] = str(args.port)
if args.folders:
    os.environ["MEDIA_ROOTS"] = ":".join(str(Path(f).expanduser().resolve()) for f in args.folders)
    os.environ["CUTMOVIE_ROOTS_FROM_ARGS"] = "1"
elif "MEDIA_ROOTS" not in os.environ:
    os.environ["MEDIA_ROOTS"] = str(Path.home() / "Videos")
if args.export:
    os.environ["EXPORT_DIR"] = str(Path(args.export).expanduser().resolve())
    os.environ["CUTMOVIE_EXPORT_FROM_ARGS"] = "1"

os.chdir(Path(__file__).resolve().parent)
uvicorn.run("app.main:app", host="127.0.0.1" if args.local else "0.0.0.0", port=args.port)
