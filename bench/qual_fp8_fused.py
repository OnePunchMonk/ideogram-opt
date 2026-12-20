"""Qualitative images for the fused FP8 flag: reference vs fp8_fused_mlp vs +compile (GPU). Prints base64 JPEGs."""
import base64, io, sys
import torch
from ideogram4.pipeline_ideogram4_6 import Ideogram4_6Pipeline

PROMPTS = {
  "fox": "a red fox standing in fresh snow at dawn, photograph",
  "sign": 'a weathered wooden sign above a cafe door that reads "OPEN LATE", warm evening light, photograph',
}
CFGS = {"reference": {}, "fp8_fused_mlp": {"fp8_fused_mlp": True},
        "fp8_fused_mlp_compile": {"fp8_fused_mlp": True, "compile_transformer": True}}


def main():
  print("device", torch.cuda.get_device_name(0), flush=True)
  pipe = Ideogram4_6Pipeline.from_pretrained(device="cuda", dtype=torch.bfloat16)
  for pn, prompt in PROMPTS.items():
    for label, flags in CFGS.items():
      img = pipe(prompt, height=1024, width=1024, seed=0, raise_on_caption_issues=False, snapback=False, **flags)[0]
      buf = io.BytesIO(); img.convert("RGB").save(buf, "JPEG", quality=88)
      print(f"IMG_BEGIN {pn} {label}", flush=True); print(base64.b64encode(buf.getvalue()).decode(), flush=True); print("IMG_END", flush=True)


if __name__ == "__main__":
  sys.exit(main())
