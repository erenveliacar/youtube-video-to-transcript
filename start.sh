#!/bin/bash
# Start YouTube Video to Transcript (Linux and macOS).
#   ./start.sh                     start the app
#   ./start.sh --install-shortcut  add an app-menu shortcut (Linux)
cd "$(dirname "$0")" || exit 1
APP_DIR="$(pwd)"

pause_and_exit() { echo; read -r -p "Press Enter to close..."; exit 1; }

if [ "$1" = "--install-shortcut" ]; then
  if [ "$(uname)" != "Linux" ]; then echo "Shortcuts are only supported on Linux."; exit 1; fi
  chmod +x "$APP_DIR/start.sh"
  mkdir -p ~/.local/share/applications
  cat > ~/.local/share/applications/youtube-video-to-transcript.desktop <<DESKTOP
[Desktop Entry]
Type=Application
Name=YouTube Video to Transcript
Comment=Transcribe YouTube videos on your computer
Exec="$APP_DIR/start.sh"
Path=$APP_DIR
Icon=audio-x-generic
Terminal=true
Categories=AudioVideo;Utility;
DESKTOP
  echo "Shortcut added. Search for \"YouTube Video to Transcript\" in your app menu."
  exit 0
fi

# --- NVIDIA GPU (Linux)
USE_GPU=0
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  USE_GPU=1
elif command -v lspci >/dev/null 2>&1 && lspci | grep -qi nvidia; then
  echo "An NVIDIA GPU was found, but its driver is not installed or not working."
  echo "Without it the app runs on the CPU (much slower). To install the driver:"
  echo "  sudo ubuntu-drivers install    then restart the computer"
  echo
fi

# --- Python virtual environment
if [ ! -x .venv/bin/python ]; then
  PY=""
  # Python 3.15+ is not supported yet: some pinned packages have no builds for it.
  for c in python3.13 python3.12 python3.14 python3.11 python3.10 python3; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 14))'; then
      PY="$c"; break
    fi
  done
  if [ -z "$PY" ]; then
    echo "Python 3.10 to 3.14 is required (3.13 recommended)."
    echo "  Ubuntu/Debian:  sudo apt install python3 python3-venv"
    echo "  macOS:          brew install python"
    pause_and_exit
  fi
  echo "First run: creating a virtual environment with $PY..."
  if ! "$PY" -m venv .venv; then
    rm -rf .venv
    echo
    echo "Could not create the virtual environment."
    echo "  Ubuntu/Debian:  sudo apt install python3-venv"
    pause_and_exit
  fi
fi

# --- Dependencies (re-installed whenever the requirement files change)
WANTED="$(cat requirements.txt; [ "$USE_GPU" = 1 ] && cat requirements-gpu.txt)"
if [ "$WANTED" != "$(cat .venv/.installed-requirements 2>/dev/null)" ]; then
  echo "Installing dependencies (the first time this takes a few minutes)..."
  .venv/bin/python -m pip install --quiet --upgrade pip
  .venv/bin/python -m pip install --quiet -r requirements.txt || pause_and_exit
  if [ "$USE_GPU" = 1 ]; then
    echo "Installing NVIDIA GPU support..."
    .venv/bin/python -m pip install --quiet -r requirements-gpu.txt || pause_and_exit
  fi
  printf '%s' "$WANTED" > .venv/.installed-requirements
fi

# Let the Whisper engine find the pip-installed NVIDIA library.
if [ "$USE_GPU" = 1 ]; then
  CUBLAS_DIR="$(ls -d .venv/lib/python3*/site-packages/nvidia/cublas/lib 2>/dev/null | head -1)"
  [ -n "$CUBLAS_DIR" ] && export LD_LIBRARY_PATH="$APP_DIR/$CUBLAS_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

exec .venv/bin/python app.py "$@"
