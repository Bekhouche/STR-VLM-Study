#!/bin/bash
# Every table, figure and number of the paper from the predictions (no GPU needed once the GPU steps have run).
#
#   bash reproduce.sh
#
# The ablation, Table 6, complexity and latency files are downloaded from the Hugging Face Hub
# (scripts/download_predictions.py), unless the GPU steps below were run instead (see README.md):
#   bash scripts/run_ablations.sh      # keep-ratio and prompt runs (Tables 7 and 9)
#   python scripts/complexity.py       # parameters and GFLOPs (complexity table)
#   bash scripts/run_latency.sh        # latency and GPU memory (complexity table)
#   realpairs/                         # authors'-code checkpoints (Table 6), see realpairs/README.md
set -eu
cd "$(dirname "$0")"
python scripts/collect_board.py                       # board predictions at tag 2026.6 -> predictions/
if [ -d runs ]; then python scripts/import_runs.py      # own ablation runs -> predictions/
elif [ ! -f results/complexity.json ]; then python scripts/download_predictions.py; fi
python scripts/paper_tables.py                        # outputs/tables/
python scripts/paper_figures.py                       # outputs/figures/
python scripts/paper_qualitative_figure.py
python scripts/bootstrap_ci.py                        # results/bootstrap_ci.json
python scripts/export_metrics_csv.py                  # results/per_dataset_metrics.csv
python scripts/score_32b.py > /dev/null               # results/qwen3vl32b_metrics.json
python scripts/paper_text_numbers.py > /dev/null      # results/text_numbers.json
if ls predictions_realpairs/*.jsonl >/dev/null 2>&1; then python realpairs/score_realpairs.py; fi
