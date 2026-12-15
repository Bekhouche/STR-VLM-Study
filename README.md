# STR-VLM-Study

Code of the paper *A Comparative Study of Scene Text Recognition: Specialized Models vs. Vision-Language Models*.

The study compares 19 specialized scene text recognition (STR) models, 2 OCR-specialized vision-language models
(VLMs) and 5 general open-weight VLMs on 18 datasets under one protocol. Every model of the main tables runs in
[TysirAI](https://github.com/tysirai/tysirai) ([doi:10.5281/zenodo.24922611](https://doi.org/10.5281/zenodo.24922611)),
and every number of the paper is computed from the predictions of the
[TysirAI STR board](https://huggingface.co/datasets/tysirai/STR-Leaderboard-results) at tag **2026.6**. This
repository holds no model and no framework code: it downloads these predictions, runs the extra experiments with
TysirAI, and writes the tables, figures and numbers of the paper.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # TysirAI 0.0.9 with its vision, VLM and data extras
tysirai data scan /path/to/str-datasets
```

With uv, use `uv pip install --no-sources -r requirements.txt`: without `--no-sources`, uv takes the CPU wheels of
PyTorch named in TysirAI's `pyproject.toml`. The PyPI wheels of PyTorch are built with CUDA on Linux.

TysirAI hosts no data. Its dataset cards give the source and terms of each dataset
([docs/data.md](https://github.com/tysirai/tysirai/blob/v0.0.9/docs/data.md)), and `tysirai data scan` checks the
local copies against the checksums of the cards. The study needs the test copies of IIIT5K, SVT, IC03, IC13, IC15,
SVTP, CUTE80, SVHN, COCO-Text V2 (validation split), TextZoom and the Union14M-Benchmark.

## Reproduce the paper

```bash
bash reproduce.sh
```

This downloads the board predictions of the 27 models (the 26 models of the main tables and Qwen3-VL-32B) and
writes them to `predictions/`. It also downloads the files that are not on the board from
[Bekhouche/STR-VLM-Study](https://huggingface.co/datasets/Bekhouche/STR-VLM-Study) on the Hugging Face Hub, at the
commit used for the paper (`scripts/download_predictions.py`): the keep-ratio and prompt ablations, the Table 6
predictions, and the complexity and latency measurements. It then computes everything, without a GPU:

| Output | Script | Paper |
|---|---|---|
| `outputs/tables/tab_classic.tex`, `tab_harder.tex`, `tab_u14m.tex`, `tab_summary.tex`, `tab_incomplete.tex` | `scripts/paper_tables.py` | Tables 3 to 5 and appendix |
| `outputs/tables/tab_prompt.tex`, `tab_keepratio.tex` | `scripts/paper_tables.py` | prompt and keep-ratio tables |
| `outputs/tables/tab_complexity.tex` | `scripts/paper_tables.py` | complexity table |
| `outputs/tables/tab_realpairs.tex` | `realpairs/score_realpairs.py` | Table 6 |
| `outputs/figures/` | `scripts/paper_figures.py`, `scripts/paper_qualitative_figure.py` | Figures |
| `results/bootstrap_ci.json` | `scripts/bootstrap_ci.py` | 95% intervals and p-values |
| `results/qwen3vl32b_metrics.json` | `scripts/score_32b.py` | scaling paragraph (Qwen3-VL-32B) |
| `results/text_numbers.json` | `scripts/paper_text_numbers.py` | numbers quoted in the text |
| `results/per_dataset_metrics.csv` | `scripts/export_metrics_csv.py` | word accuracy, exact match and 1-NED per model and dataset |

The metric is word accuracy after lowercasing and keeping only `[a-z0-9]`; group averages are unweighted means over
their datasets (`scripts/paper_data.py`).

## GPU steps

These steps make the downloaded files again. Run them before `reproduce.sh`, which then uses their outputs instead
of the download; each writes its own outputs and skips what is already done.

```bash
export CUDA_VISIBLE_DEVICES=0
bash scripts/run_ablations.sh          # keep-ratio input (19 STR models) and 2 prompts (5 general VLMs)
python scripts/complexity.py           # parameters and GFLOPs at a 32x128 input
bash scripts/run_latency.sh            # latency and peak GPU memory, one crop at a time
bash scripts/check_aster_input.sh      # ASTER at 32x128 and 64x256 (Methods section)
python scripts/restoration_audit.py    # sample of 100 restorations for the manual audit
```

The ablations are `tysirai evaluate` runs with one changed node argument (`--set`), for example
`--set processing.keep_ratio=true`; runs with changed arguments are never used on the board. To check that a local
run gives the board's predictions, evaluate a model with `tysirai evaluate tysirai/<model> --protocol
str/benchmark@v1` and run `python scripts/collect_board.py --check`.

The 3 models trained with TysirAI for the paper (CRNN-MJST, PBBN-CTC and PBBN-BiLSTM, recipes
`crnn-mjst-v1.yaml`, `pbbn-ctc-mjst-v1.yaml` and `pbbn-bilstm-mjst-v1.yaml`) are not in TysirAI 0.0.9: their GPU
steps need TysirAI at commit `d6defca`, which contains all 3, installed in the same way.

## Same architecture, synthetic or real training data (Table 6)

The real-data checkpoints of Table 6 are not TysirAI models: they are run with their authors' code, as described
in [realpairs/README.md](realpairs/README.md). The synthetic-data rows of the table are the TysirAI predictions of
the main tables.

## Layout

```
scripts/      board predictions, TysirAI runs, tables, figures and numbers of the paper
realpairs/    the authors'-code checkpoints of Table 6
reproduce.sh  every table, figure and number of the paper
```

Downloaded and computed files (`board/`, `predictions/`, `predictions_realpairs/`, `runs/`, `results/`, `outputs/`)
are not tracked.

## Citation

Please cite the paper (reference added on publication) and TysirAI:

```bibtex
@misc{bekhouche_tysirai,
  author = {Bekhouche, Salah Eddine},
  title = {{TysirAI}},
  year = {2026},
  publisher = {Zenodo},
  doi = {10.5281/zenodo.24922611},
  url = {https://doi.org/10.5281/zenodo.24922611}
}
```

## License

Apache-2.0 (see [LICENSE](LICENSE)). The datasets and model weights keep their own terms.
