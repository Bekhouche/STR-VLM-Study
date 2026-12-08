"""Parameters and GFLOPs of the models of the main tables, with TysirAI's counter (tysirai.eval.complexity).

GFLOPs: one forward pass of a single 32x128 crop (each model resizes it to its own input size), the decoding loop
included; the fused attention kernels are counted by TysirAI's attention mapping. GFLOPs are not given for the VLMs,
whose cost depends on the number of visual and generated tokens; their parameters are counted on the loaded model.

    CUDA_VISIBLE_DEVICES=0 python scripts/complexity.py          # -> results/complexity.json
"""
import json
import os

import torch
from PIL import Image

import paper_data as pd
from collect_board import NAMES

OUT = os.path.join(pd.RESULTS, "complexity.json")
VLM_GROUPS = ("ocr_vlm", "vlm")


def crop():
    """The first IIIT5K crop resized to 32x128 (the input of the paper's GFLOPs), as TysirAI's evaluator passes an
    image: a uint8 tensor of shape (1, 3, H, W)."""
    from torchvision.transforms.functional import pil_to_tensor
    image = pd.crops("IIIT5K")[0]["image"].convert("RGB").resize((128, 32), Image.BICUBIC)
    return pil_to_tensor(image).unsqueeze(0)


def main():
    from tysirai.api import load
    from tysirai.eval.complexity import complexity

    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    image = crop().to(device)
    for name, study in NAMES.items():
        if study not in pd.GROUP or study in out:
            continue
        model = load(f"tysirai/{name}").to(device).eval()
        if pd.GROUP[study] in VLM_GROUPS:
            params = sum(p.numel() for p in {id(p): p for p in model.parameters()}.values())
            for module in model.modules():  # nodes that load their model themselves report its size
                extra = getattr(module, "external_size", None)
                if callable(extra):
                    params += extra()["parameters"]
            out[study] = {"tysirai": f"tysirai/{name}", "parameters": params, "gflops": None}
        else:
            c = complexity(model, {"images": image})
            out[study] = {"tysirai": f"tysirai/{name}", "parameters": c["parameters"], "gflops": c["flops"] / 1e9}
        print(f"{study:32s} {out[study]['parameters'] / 1e6:9.1f} M  {out[study]['gflops'] or 0:8.2f} GFLOPs", flush=True)
        os.makedirs(pd.RESULTS, exist_ok=True)
        json.dump(out, open(OUT, "w"), indent=1)  # after each model: a long run can be resumed
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
