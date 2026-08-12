#!/bin/zsh
set -eu

signal_root="${0:A:h}"
cd "$signal_root"

TRAPZERR() {
  echo
  echo "Signal Shift could not finish setup. The error is shown above."
  read -r "?Press Return to close."
}

if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3 is required. Install it from https://www.python.org/downloads/"
  read -r "?Press Return to close."
  exit 1
fi

if ! python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)'; then
  echo "Python 3.10 or newer is required. Install it from https://www.python.org/downloads/"
  read -r "?Press Return to close."
  exit 1
fi

if ! command -v ollama >/dev/null 2>&1; then
  echo "Ollama is required for free local rewriting."
  echo "Install it from https://ollama.com/download, then double-click this file again."
  if command -v open >/dev/null 2>&1; then
    open "https://ollama.com/download"
  fi
  read -r "?Press Return to close."
  exit 1
fi

if ! curl --silent --fail --max-time 2 http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  echo "Starting Ollama…"
  open -a Ollama >/dev/null 2>&1 || true
  signal_wait=0
  while ! curl --silent --fail --max-time 2 http://127.0.0.1:11434/api/tags >/dev/null 2>&1; do
    signal_wait=$((signal_wait + 1))
    if [ "$signal_wait" -ge 15 ]; then
      echo "Ollama did not start. Open the Ollama app, then try again."
      read -r "?Press Return to close."
      exit 1
    fi
    sleep 1
  done
fi

if ! ollama list 2>/dev/null | awk 'NR > 1 {print $1}' | grep -Eq '^llama3\.2(:latest)?$'; then
  echo "The default local model (llama3.2) needs to be downloaded once."
  read -r "?Download it now? [y/N] " signal_answer
  case "$signal_answer" in
    y|Y|yes|YES) ollama pull llama3.2 ;;
    *) echo "Nothing was downloaded."; exit 1 ;;
  esac
fi

if [ ! -x ".venv/bin/python" ]; then
  echo "Preparing Signal Shift for first use…"
  python3 -m venv .venv
fi

".venv/bin/python" -m pip install --quiet --disable-pip-version-check .
exec ".venv/bin/watermark-remove" app
