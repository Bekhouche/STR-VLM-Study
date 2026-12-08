# Table 6: checkpoints run with their authors' code

Table 6 compares the same architecture trained on synthetic and on real images. The synthetic-data rows of CRNN, TRBA
and ABINet are the TysirAI models of the main tables (board predictions). The other checkpoints are not TysirAI
models; they are run here with their authors' code and preprocessing, on the same local TysirAI copies of the 18
datasets (`common.py`), and written to `predictions_realpairs/<name>.jsonl`.

| Name | Checkpoint | Code | Script |
|---|---|---|---|
| CRNN-real, TRBA-real, ABINet-real, ViTSTR-real, PARSeq-strhub | released with PARSeq (`create_model(<key>, pretrained=True)`) | [baudm/parseq](https://github.com/baudm/parseq) v1.0.0 (strhub) | `eval_parseq_release.py` |
| IGTR-syn, IGTR-u14m | IGTR-PD, MJ+ST and Union14M-L, linked in `configs/rec/igtr/readme.md` of OpenOCR | [Topdu/OpenOCR](https://github.com/Topdu/OpenOCR) | `eval_openocr.py` |
| SMTR-syn, SMTR-u14m | SMTR, MJ+ST and Union14M-L, linked in `configs/rec/smtr/readme.md` of OpenOCR | Topdu/OpenOCR | `eval_openocr.py` |
| SVTRv2-B-real | SVTRv2-B (`svtrv2_smtr_gtc_rctc`), Union14M-L-Filter | Topdu/OpenOCR | `eval_svtrv2.py` |

The scripts run in the same environment as the rest of the repository. Install the authors' requirements there
with the pinned numpy kept (`pip install -r /path/to/OpenOCR/requirements.txt`, and `strhub` from parseq), and put
their code on `PYTHONPATH` as below.

```bash
# PARSeq release (installs its weights on first use)
PYTHONPATH=/path/to/parseq python realpairs/eval_parseq_release.py

# OpenOCR checkpoints: a folder with best.pth and the training config of each
cd /path/to/OpenOCR
PYTHONPATH=. python /path/to/STR-VLM-Study/realpairs/eval_openocr.py SMTR-syn /path/to/smtr_syn focalsvtr_smtr_syn.yml
PYTHONPATH=. python /path/to/STR-VLM-Study/realpairs/eval_svtrv2.py /path/to/svtrv2_smtr_gtc_rctc

# Table 6 and results/realpairs_metrics.json
python realpairs/score_realpairs.py
```

`ONLY_DATASETS=IIIT5K,SVT` runs a subset and writes `<name>_test.jsonl`, which `score_realpairs.py` ignores.
The synthetic SMTR checkpoint is labelled MJ+ST after the SMTR paper (Appendix C, Table 8).
