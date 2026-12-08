"""Real-data checkpoints released with PARSeq (baudm/parseq v1.0.0), run with the authors' code (strhub) and test
transforms on the 18 datasets: CRNN, TRBA and ABINet trained on real data (Table 6), ViTSTR (metrics only), and PARSeq
itself as a check against the TysirAI port.

    PYTHONPATH=<parseq>/src python realpairs/eval_parseq_release.py
Output: predictions_realpairs/<CRNN|TRBA|ABINet|ViTSTR>-real.jsonl, PARSeq-strhub.jsonl
"""
import os

import torch
import torchvision.transforms as T
from strhub.models.utils import create_model

from common import datasets, report, write

MODELS = {"crnn": "CRNN-real", "trba": "TRBA-real", "abinet": "ABINet-real", "vitstr": "ViTSTR-real",
          "parseq": "PARSeq-strhub"}
BATCH = 256


@torch.inference_mode()
def main():
    for key, name in MODELS.items():
        model = create_model(key, pretrained=True).eval().cuda()
        # Same as SceneTextDataModule.get_transform (test time): bicubic resize, [-1, 1].
        tf = T.Compose([T.Resize(model.hparams.img_size, T.InterpolationMode.BICUBIC), T.ToTensor(),
                        T.Normalize(0.5, 0.5)])
        results = []
        for dataset, data in datasets():
            preds, targets = [], []
            for start in range(0, len(data), BATCH):
                batch = data[start:start + BATCH]
                x = torch.stack([tf(im.convert("RGB")) for im in batch["image"]]).cuda()
                labels, _ = model.tokenizer.decode(model(x).softmax(-1))
                preds += labels
                targets += batch["text"]
            report(name, dataset, preds, targets)
            results.append((dataset, preds, targets))
        write(name, results, test=bool(os.environ.get("ONLY_DATASETS")))
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
