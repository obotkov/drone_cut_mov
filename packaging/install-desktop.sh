#!/usr/bin/env bash
# Добавляет Cut Movie в меню приложений (GNOME/KDE) с иконкой.
# Запуск из корня репозитория:  bash packaging/install-desktop.sh
set -euo pipefail
APPDIR="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-$APPDIR/.venv/bin/python}"
[ -x "$PYTHON" ] || PYTHON="$(command -v python3)"

install -Dm644 "$APPDIR/packaging/cut-movie.png" "$HOME/.local/share/icons/hicolor/256x256/apps/cut-movie.png"
install -Dm644 "$APPDIR/web/favicon.svg" "$HOME/.local/share/icons/hicolor/scalable/apps/cut-movie.svg"
mkdir -p "$HOME/.local/share/applications"
sed -e "s|@APPDIR@|$APPDIR|g" -e "s|@PYTHON@|$PYTHON|g" "$APPDIR/packaging/cut-movie.desktop" \
  > "$HOME/.local/share/applications/cut-movie.desktop"
gtk-update-icon-cache -q "$HOME/.local/share/icons/hicolor" 2>/dev/null || true
update-desktop-database -q "$HOME/.local/share/applications" 2>/dev/null || true
echo "Готово: Cut Movie появился в меню приложений."
