"""Predictions and measurements of the study that are not on the TysirAI board, from the Hugging Face Hub.

With them, reproduce.sh rebuilds every table and number of the paper without a GPU:
  predictions/tysirai_<model>__<kind>.jsonl   keep-ratio and prompt ablations (scripts/run_ablations.sh)
  predictions_realpairs/<name>.jsonl          Table 6 checkpoints run with their authors' code (realpairs/)
  results/complexity.json                     parameters and GFLOPs (scripts/complexity.py)
  results/latency_tysirai.json, results/latency/  latency and GPU memory (scripts/run_latency.sh)

    python scripts/download_predictions.py
"""

import os

from huggingface_hub import snapshot_download

REPO = "Bekhouche/STR-VLM-Study"
REVISION = os.environ.get("PREDICTIONS_REVISION", "970c121f04d5bc886fbbc03419e303179445b360")  # the files of the paper
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    snapshot_download(REPO, repo_type="dataset", revision=REVISION, local_dir=ROOT,
                      allow_patterns=["predictions/*", "predictions_realpairs/*", "results/*"])
    print(f"{REPO}@{REVISION} -> predictions/, predictions_realpairs/, results/")
