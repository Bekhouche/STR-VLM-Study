"""Parameters, GFLOPs, latency and peak GPU memory of the 3 OpenOCR checkpoints of the summary table (IGTR-PD, SMTR
and SVTRv2-B, trained on Union14M-L / Union14M-L-Filter), with the protocol of the TysirAI models of Table A.1:

  GFLOPs   TysirAI's counter (tysirai.eval.complexity) on one forward pass of the first IIIT5K crop, resized to
           32x128 and then by the model's own preprocessing (as in eval_openocr.py / eval_svtrv2.py)
  latency  the setting of `tysirai benchmark-latency`: batch size 1, the first 10 IIIT5K crops not timed, the next
           200 timed twice, median; each call is timed around the authors' recognizer (preprocessing, model,
           decoding); peak memory is the most memory allocated by torch during the timed passes, weights included

    cd <OpenOCR> && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=<OpenOCR> python <this repo>/realpairs/complexity_openocr.py \
        <openocr_ckpt folder> <svtrv2_smtr_gtc_rctc folder>
Output: results/complexity_openocr.json
"""
import json
import os
import statistics
import sys
import time

import cv2
import numpy as np
import torch
import yaml
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import pd  # noqa: E402
from tools.infer_rec import OpenRecognizer  # noqa: E402

CKPT, SVTRV2 = sys.argv[1:3]
MODELS = {  # study name: (folder, config, OpenOCR evaluation preprocessing (eval_openocr.py) or inference (eval_svtrv2.py))
    "IGTR-u14m": (os.path.join(CKPT, "igtr_u14m"), "svtr_base_igtr_u14m.yml", True),
    "SMTR-u14m": (os.path.join(CKPT, "smtr_u14m"), "focalsvtr_smtr.yml", True),
    "SVTRv2-B-real": (SVTRV2, "configs/rec/svtrv2/svtrv2_smtr_gtc_rctc_infer.yml", False),
}
OUT = os.path.join(pd.RESULTS, "complexity_openocr.json")


def recognizer(folder, config, ratio):
    cfg = yaml.safe_load(open(os.path.join(folder, config) if ratio else config))
    cfg["Global"]["pretrained_model"] = os.path.join(folder, "best.pth")
    cfg["Global"]["checkpoints"] = None
    rec = OpenRecognizer(config=cfg, backend="torch", use_gpu="true")
    if ratio:  # as eval_openocr.py: RatioDataSet.resize_norm_img with padding off, BGR input
        loader, dset = cfg["Eval"]["loader"], cfg["Eval"]["dataset"]
        lo, hi = loader.get("min_ratio", 1), loader.get("max_ratio", 12)
        base = dset.get("base_shape", [[64, 64], [96, 48], [112, 40], [128, 32]])

        def resize(data):
            img = data["image"]
            h, w = img.shape[:2]
            r = int(np.clip(np.around(w / h), lo, hi))
            iw, ih = base[r - 1] if r <= 4 else [32 * r, 32]
            x = cv2.resize(img, (iw, ih), interpolation=cv2.INTER_LINEAR).astype("float32")
            data["image"] = (x.transpose((2, 0, 1)) / 255 - 0.5) / 0.5
            return data
        rec.ops = [None, resize, lambda data: [data["image"]]]
        rec.transform = lambda data, ops: [o(data) for o in ops][-1]
        to_input = lambda im: cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR)  # noqa: E731
    else:
        to_input = lambda im: im.convert("RGB")  # noqa: E731
    return rec, to_input


def main():
    from tysirai.eval.complexity import complexity

    images = list(pd.crops("IIIT5K").select(range(210))["image"])
    out = {}
    for name, (folder, config, ratio) in MODELS.items():
        rec, to_input = recognizer(folder, config, ratio)
        first = images[0].convert("RGB").resize((128, 32), Image.BICUBIC)
        x = rec.transform({"image": to_input(first)}, rec.ops[1:])[0]
        x = torch.from_numpy(np.asarray(x, dtype=np.float32))[None].to(rec.device)
        c = complexity(rec.model, {"x": x})

        def timed(im):
            torch.cuda.synchronize()
            t = time.perf_counter()
            text = rec(img_numpy=to_input(im), batch_num=1)[0]["text"]
            torch.cuda.synchronize()
            return (time.perf_counter() - t) * 1000, text
        for im in images[:10]:
            timed(im)
        torch.cuda.reset_peak_memory_stats()
        passes = [[timed(im) for im in images[10:]] for _ in range(2)]
        times = [ms for p in passes for ms, _ in p]
        labels = list(pd.crops("IIIT5K").select(range(10, 210))["text"])
        out[name] = {"parameters": c["parameters"], "gflops": c["flops"] / 1e9, "flops_counter": c["flops_counter"],
                     "input_shape": list(x.shape), "ms_per_crop_median": statistics.median(times),
                     "ms_per_crop_mean": statistics.fmean(times),
                     "peak_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
                     "word_accuracy": 100 * sum(pd.alnum(t) == pd.alnum(y) for (_, t), y in zip(passes[0], labels)) / 200,
                     "device": torch.cuda.get_device_name(), "torch": torch.__version__}
        print(name, {k: out[name][k] for k in ("parameters", "gflops", "ms_per_crop_median", "peak_memory_gb", "word_accuracy")}, flush=True)
        del rec
        torch.cuda.empty_cache()
    json.dump(out, open(OUT, "w"), indent=1)
    print("->", OUT)


if __name__ == "__main__":
    main()
