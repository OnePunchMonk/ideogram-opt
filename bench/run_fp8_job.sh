#!/bin/bash
set -euo pipefail

apt-get update -qq
apt-get install -y -qq python3-pip git >/dev/null
pip install --break-system-packages -q uv
uv venv -q -p 3.12 /opt/v
VIRTUAL_ENV=/opt/v uv pip install -q \
  torch "transformers>=5.7.0,<5.40" accelerate safetensors einops sentencepiece \
  pillow "huggingface_hub>=0.26.0" requests numpy peft "bitsandbytes>=0.49.2" \
  opencv-python-headless

export PYTHONPATH=/code/src
/opt/v/bin/python -u /code/bench/bench_fp8_report.py
