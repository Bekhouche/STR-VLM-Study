"""SVTRv2-B trained on Union14M-L-Filter (released by the OpenOCR authors), run on the 18 datasets with the authors'
code and inference preprocessing (OpenRecognizer, multi-size resizing), one crop per batch.

    cd <OpenOCR> && PYTHONPATH=<OpenOCR> python <this repo>/realpairs/eval_svtrv2.py CKPT_DIR
    CKPT_DIR holds best.pth of svtrv2_smtr_gtc_rctc (README of this folder)
Output: predictions_realpairs/SVTRv2-B-real.jsonl
"""
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import datasets, report, write  # noqa: E402
from tools.infer_rec import OpenRecognizer  # noqa: E402

NAME = "SVTRv2-B-real"
CKPT_DIR = sys.argv[1]

cfg = yaml.safe_load(open("configs/rec/svtrv2/svtrv2_smtr_gtc_rctc_infer.yml"))  # authors' inference config
cfg["Global"]["pretrained_model"] = os.path.join(CKPT_DIR, "best.pth")
cfg["Global"]["checkpoints"] = None
rec = OpenRecognizer(config=cfg, backend="torch", use_gpu="true")

results = []
for dataset, data in datasets():
    preds = [rec(img_numpy=im.convert("RGB"), batch_num=1)[0]["text"] for im in data["image"]]
    targets = list(data["text"])
    report(NAME, dataset, preds, targets)
    results.append((dataset, preds, targets))
write(NAME, results, test=bool(os.environ.get("ONLY_DATASETS")))
