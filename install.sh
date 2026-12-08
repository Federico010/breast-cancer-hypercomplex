#!/usr/bin/env bash
# Install the system packages, create .venv and install the Python dependencies.
# Usage: ./install.sh [--cpu]    (--cpu installs the CPU-only PyTorch wheels)
set -euo pipefail
cd "$(dirname "$0")"

if command -v apt-get >/dev/null; then
    sudo apt-get update
    xargs -a apt-packages.txt sudo apt-get install -y
fi

python3 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip setuptools wheel
if [[ "${1:-}" == "--cpu" ]]; then
    pip install torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 --index-url https://download.pytorch.org/whl/cpu
fi
pip install -r requirements.txt
pip check || true

echo
echo "Done. Activate with: source .venv/bin/activate"
echo "Tests: python -m pytest tests"
