#!/bin/bash
set -euo pipefail
apt-get update -qq
apt-get install -y -qq python3-pip git >/dev/null
pip install -q uv
uv venv -q -p 3.12 /opt/v
VIRTUAL_ENV=/opt/v uv pip install -q torch "transformers>=5.7.0,<5.40" accelerate safetensors einops sentencepiece pillow "huggingface_hub>=0.26.0" requests numpy peft "bitsandbytes>=0.49.2" opencv-python-headless
cd /code
export PYTHONPATH=/code/src
if [ "${MODE:-smoke}" = "smoke" ]; then
  /opt/v/bin/python -c 'import ideogram4, torch, transformers; print("IMPORT_OK", torch.__version__, transformers.__version__)'
else
  nvidia-smi --query-gpu=name,driver_version --format=csv
  if [ "${SCRIPT:-bench.py}" = "bench_fidelity.py" ]; then /opt/v/bin/python -u /code/bench_fidelity.py; else /opt/v/bin/python -u /code/bench.py; fi
fi
