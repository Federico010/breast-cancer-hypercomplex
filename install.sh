#!/bin/bash

echo "[INFO] Installing base libraries for breast cancer classification..."

echo "[INFO] Python version: $(python --version)"
echo "[INFO] Pip version: $(pip --version)"

pip install --upgrade pip setuptools wheel
pip install "numpy>=1.25,<1.27"
pip install torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2

pip install \
    pandas==2.2.2 \
    scikit-learn==1.4.2 \
    scipy==1.14.0 \
    scikit-image==0.22.0 \
    opencv-python==4.8.1.78 \
    pillow==10.3.0 \
    matplotlib==3.8.4 \
    seaborn==0.13.2 \
    tqdm==4.67.0 \
    pyyaml==6.0.2 \
    pydicom==3.0.1 \
    torchinfo==1.8.0

pip install lime==0.2.0.1 shap==0.48.0

pip check || true

echo "[INFO] Installation complete!"
