#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="${VENV_DIR:-${SCRIPT_DIR}/.venv}"
PYTHON_BIN="${PYTHON_BIN:-}"

echo "=== PPE compliance env (pip + venv) ==="
echo "Venv: ${VENV_DIR}"

# OSC login/GPU nodes default to Python 3.9; RF-DETR needs 3.10+.
if command -v module &>/dev/null; then
  module load python/3.12 2>/dev/null || module load python/3.10 2>/dev/null || true
fi

pick_python() {
  if [[ -n "${PYTHON_BIN}" ]]; then
    echo "${PYTHON_BIN}"
    return
  fi

  for candidate in python3.12 python3.10 python3; do
    if command -v "${candidate}" >/dev/null 2>&1; then
      version="$("${candidate}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
      major="${version%%.*}"
      minor="${version#*.}"
      if (( major > 3 || (major == 3 && minor >= 10) )); then
        echo "${candidate}"
        return
      fi
    fi
  done

  echo ""
}

PYTHON_BIN="$(pick_python)"
if [[ -z "${PYTHON_BIN}" ]]; then
  echo "Python 3.10+ not found."
  echo "On OSC, run: module load python/3.12"
  exit 1
fi

echo "Python: ${PYTHON_BIN} ($(${PYTHON_BIN} --version))"

if [[ ! -d "${VENV_DIR}" ]]; then
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

pip install --upgrade pip wheel

# Install CUDA PyTorch first (matches OSC ascend / debug-nextgen GPUs).
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128

pip install -r "${SCRIPT_DIR}/requirements.txt"

echo
echo "=== Activate ==="
echo "  module load python/3.12   # if not already loaded"
echo "  source ${VENV_DIR}/bin/activate"
echo
echo "=== Quick test ==="
python -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())"
python -c "import rfdetr, supervision; print('rfdetr + supervision OK')"
