"""OpenOCR checkpoints released by their authors (IGTR-PD and SMTR, trained on MJ+ST and on Union14M-L), run on the 18
datasets with the authors' code and their evaluation preprocessing: the RatioDataSet of tools/data/ratio_dataset.py
with padding off (BGR image, width/height ratio rounded and clipped to [min_ratio, max_ratio], cv2 bilinear resize to
base_shape[ratio - 1] or 32 x 32*ratio, scaled to [-1, 1]), one crop per batch.

    cd <OpenOCR> && PYTHONPATH=<OpenOCR> python <this repo>/realpairs/eval_openocr.py NAME CKPT_DIR CONFIG.yml
    NAME: IGTR-syn, IGTR-u14m, SMTR-syn or SMTR-u14m; CKPT_DIR holds best.pth and CONFIG.yml (README of this folder)
Output: predictions_realpairs/<NAME>.jsonl
"""
import os
import sys

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import datasets, report, write  # noqa: E402
from tools.infer_rec import OpenRecognizer  # noqa: E402

NAME, CKPT_DIR, CFG = sys.argv[1:4]

cfg = yaml.safe_load(open(os.path.join(CKPT_DIR, CFG)))
cfg["Global"]["pretrained_model"] = os.path.join(CKPT_DIR, "best.pth")
cfg["Global"]["checkpoints"] = None
rec = OpenRecognizer(config=cfg, backend="torch", use_gpu="true")

loader, dset = cfg["Eval"]["loader"], cfg["Eval"]["dataset"]
MAX_RATIO, MIN_RATIO = loader.get("max_ratio", 12), loader.get("min_ratio", 1)
BASE_SHAPE = dset.get("base_shape", [[64, 64], [96, 48], [112, 40], [128, 32]])
assert not dset.get("padding", False), "evaluation with padding is not reproduced here"


class RatioResize:
    """tools/data/ratio_dataset.py, RatioDataSet.resize_norm_img with padding=False."""

    def __call__(self, data):
        img = data["image"]  # BGR uint8, as DecodeImage(img_mode=BGR) gives it
        h, w = img.shape[:2]
        ratio = int(np.clip(np.around(w / h), MIN_RATIO, MAX_RATIO))
        imgW, imgH = BASE_SHAPE[ratio - 1] if ratio <= 4 else [32 * ratio, 32]
        x = cv2.resize(img, (imgW, imgH), interpolation=cv2.INTER_LINEAR).astype("float32")
        data["image"] = (x.transpose((2, 0, 1)) / 255 - 0.5) / 0.5
        return data


class Keep:
    def __call__(self, data):
        return [data["image"]]


# __call__ with img_numpy skips ops[0] (the decoder) and applies the rest
rec.ops = [None, RatioResize(), Keep()]
rec.transform = lambda data, ops: [o(data) for o in ops][-1]

results = []
for dataset, data in datasets():
    preds = [rec(img_numpy=cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR), batch_num=1)[0]["text"]
             for im in data["image"]]
    targets = list(data["text"])
    report(NAME, dataset, preds, targets)
    results.append((dataset, preds, targets))
write(NAME, results, test=bool(os.environ.get("ONLY_DATASETS")))
