"""Numbers for the paper, computed from the per-sample prediction files.

Every reported number is recomputed here from predictions/*.jsonl (written by collect_board.py and
import_runs.py), so tables and figures cannot drift from the predictions. Scores are cached in
results/paper_metrics.json.

Metrics (all in %):
  acc      word accuracy after lowercasing and keeping only [a-z0-9] (standard
           STR protocol; primary metric)
  exact    word accuracy after lowercasing only
  ned      1 - edit distance / max length, on the same normalised strings as acc
"""
import glob
import json
import os
import re
from collections import defaultdict

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PRED_DIR = os.environ.get("PRED_DIR", os.path.join(ROOT, "predictions"))
RESULTS = os.environ.get("RESULTS_DIR", os.path.join(ROOT, "results"))
CACHE = os.path.join(RESULTS, "paper_metrics.json")
FIG_DIR = os.environ.get("FIG_DIR", os.path.join(ROOT, "outputs", "figures"))
TABLE_DIR = os.environ.get("TABLE_DIR", os.path.join(ROOT, "outputs", "tables"))

# The 18 evaluation sets: TysirAI dataset name -> name used in the prediction files of this study.
CLASSIC_BENCHMARKS = ["IIIT5K", "SVT", "IC03", "IC13", "IC15", "SVTP", "CUTE80"]
HARD_BENCHMARKS = ["SVHN", "COCO-Text-V2", "TextZoom"]
U14M_SPLITS = ["artistic", "contextless", "curve", "incomplete", "incomplete-ori", "multi-oriented", "multi-words",
               "salient"]
U14M_BENCHMARKS = ["U14M-" + s.replace("-", "_") for s in U14M_SPLITS]
BOARD_DATASETS = CLASSIC_BENCHMARKS + HARD_BENCHMARKS + U14M_SPLITS
U14M_REPORTED = [d for d in U14M_BENCHMARKS if d != "U14M-incomplete_ori"]  # the 7 benchmark categories
TIERS = {"classic": CLASSIC_BENCHMARKS, "harder": HARD_BENCHMARKS, "u14m": U14M_REPORTED}

# (prediction-file model name, display name, group, training data)
MODELS = [
    ("VGG-CTC-STR", "VGG-CTC", "str_synth", "MJ+ST"),
    ("CRNN-STR", "CRNN", "str_synth", "MJ"),
    ("VGG-BiLSTM-CTC-STR", "VGG-BiLSTM-CTC", "str_synth", "MJ+ST"),
    ("ResNet-CTC-STR", "ResNet-CTC", "str_synth", "MJ+ST"),
    ("CRNN-MJST-STR", "CRNN-MJST", "str_synth", "MJ+ST"),
    ("PBBN-CTC-STR", "PBBN-CTC", "str_synth", "MJ+ST"),
    ("PBBN-BiLSTM-STR", "PBBN-BiLSTM", "str_synth", "MJ+ST"),
    ("ResNet-TEncoder-SRN-STR", "ResNet-TEnc-SRN", "str_synth", "MJ+ST"),
    ("TPS-ResNet-BiLSTM-CTC-STR", "TRBC", "str_synth", "MJ+ST"),
    ("TPS-ResNet-BiLSTM-Attn-STR", "TRBA", "str_synth", "MJ+ST"),
    ("TPS-ResNet-BiLSTM-Attn-CS-STR", "TRBA-CS", "str_synth", "MJ+ST"),
    ("ASTER-STR", "ASTER", "str_synth", "MJ+ST"),
    ("MORAN-STR", "MORAN", "str_synth", "MJ+ST"),
    ("DAN-STR", "DAN", "str_synth", "MJ+ST"),
    ("ABINet-STR", "ABINet", "str_synth", "MJ+ST"),
    ("MGP-STR", "MGP-STR", "str_synth", "MJ+ST"),
    ("CLIP4STR-B-STR", "CLIP4STR-B", "str_synth", "MJ+ST"),
    ("PARSeq-STR", "PARSeq", "str_real", "Real (3.3M)"),
    ("MAERec-B-STR", "MAERec-B", "str_real", "Union14M-L"),
    ("Florence-2-large", "Florence-2-L", "ocr_vlm", "--"),
    ("GOT-OCR-2.0-hf", "GOT-OCR 2.0", "ocr_vlm", "--"),
    ("Qwen3-VL-2B-Instruct", "Qwen3-VL-2B", "vlm", "--"),
    ("Qwen3-VL-8B-Instruct", "Qwen3-VL-8B", "vlm", "--"),
    ("Qwen2.5-VL-7B-Instruct", "Qwen2.5-VL-7B", "vlm", "--"),
    ("llava-v1.6-mistral-7b-hf", "LLaVA-NeXT-7B", "vlm", "--"),
    ("InternVL3-8B-hf", "InternVL3-8B", "vlm", "--"),
]
GROUPS = {
    "str_synth": "Specialized STR models, synthetic training data",
    "str_real": "Specialized STR models, real training data",
    "ocr_vlm": "OCR-specialized vision-language models (zero-shot)",
    "vlm": "General vision-language models (zero-shot)",
}
DISPLAY = {m: d for m, d, _, _ in MODELS}
GROUP = {m: g for m, _, g, _ in MODELS}
TRAINING = {m: t for m, _, _, t in MODELS}


def alnum(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def study_name(dataset):
    """TysirAI dataset name of the STR board ('curve') -> name in the prediction files ('U14M-curve')."""
    return "U14M-" + dataset.replace("-", "_") if dataset in U14M_SPLITS else dataset


def tysirai_split(dataset):
    """Board dataset name -> (TysirAI catalog name, split): the copy every board prediction refers to."""
    if dataset in U14M_SPLITS:
        return "tysirai/Union14M-L-STR@v1", "benchmark_" + dataset.replace("-", "_")
    return f"tysirai/{dataset}-STR@v1", "valid" if dataset == "COCO-Text-V2" else "test"


def crops(dataset):
    """The local TysirAI copy of a board dataset (`tysirai data scan` first), as a `datasets.Dataset` with
    `sample_id`, `image` and `text`; row i is sample `<split>/i`."""
    from tysirai.data.loaders import load_dataset
    ds = load_dataset(*tysirai_split(dataset))
    assert ds["sample_id"][:2] == [f"{tysirai_split(dataset)[1]}/0", f"{tysirai_split(dataset)[1]}/1"], dataset
    return ds


def ned(pred, ref):
    if not pred and not ref:  # e.g. a punctuation-only target, correctly read as nothing
        return 1.0
    if not pred or not ref:
        return 0.0
    import nltk
    return 1 - nltk.edit_distance(pred, ref) / max(len(pred), len(ref))


def load_rows():
    rows = defaultdict(list)  # (model, dataset) -> [(index, prediction, target)]
    for path in sorted(glob.glob(os.path.join(PRED_DIR, "*.jsonl"))):
        if "_part_" in path or "_bs2_" in path:
            continue  # unmerged partial runs
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                rows[(r["model"], r["dataset"])].append((r["index"], r["prediction"], r["target"]))
    return rows


def compute(rows):
    scores = {}
    for (model, dataset), items in rows.items():
        items.sort()
        n = len(items)
        a = sum(alnum(p) == alnum(t) for _, p, t in items) / n
        e = sum(p.lower() == t.lower() for _, p, t in items) / n
        d = sum(ned(alnum(p), alnum(t)) for _, p, t in items) / n
        scores.setdefault(model, {})[dataset] = {"acc": 100 * a, "exact": 100 * e, "ned": 100 * d, "n": n}
    return scores


def completion_rate(rows, model, dataset="U14M-incomplete"):
    """Share (%) of wrong predictions that contain the whole target and are longer,
    i.e. the model 'completes' a truncated word instead of reading it."""
    wrong = [(alnum(p), alnum(t)) for _, p, t in rows.get((model, dataset), []) if alnum(p) != alnum(t)]
    if not wrong:
        return None
    return 100 * sum(t in p and len(p) > len(t) for p, t in wrong) / len(wrong)


def full_words(rows):
    """{incomplete index: set of full words} from the labels of the two splits.

    `incomplete_ori` holds the same words before truncation (different crops, another
    order): a truncated label is paired with every full label that equals it plus
    one character at the start or the end."""
    def targets(ds):
        for (_, d), items in rows.items():
            if d == ds:
                return {i: alnum(t) for i, _, t in items}
        return {}
    trunc, full = targets("U14M-incomplete"), set(targets("U14M-incomplete_ori").values())
    by_cut = defaultdict(set)
    for w in full:
        by_cut[w[:-1]].add(w)
        by_cut[w[1:]].add(w)
    return {i: by_cut[t] for i, t in trunc.items() if by_cut.get(t)}


def restoration_rate(rows, model, pairs, dataset="U14M-incomplete"):
    """Share (%) of wrong predictions on paired truncated crops that are exactly the
    original full word, i.e. the model restored the missing character."""
    wrong = [(alnum(p), pairs[i]) for i, p, t in rows.get((model, dataset), [])
             if i in pairs and alnum(p) != alnum(t)]
    if not wrong:
        return None
    return 100 * sum(p in ws for p, ws in wrong) / len(wrong)


def ablation_names(model):
    """Prediction-file names of the ablation runs of a model."""
    return {"visible": f"{model}__visible", "multiword": f"{model}__multiword", "keepratio": f"{model}__keepratio"}


def load(refresh=False):
    """{model: {dataset: {acc, exact, ned, n}}} plus completion rates, cached."""
    if not refresh and os.path.exists(CACHE):
        newest = max(os.path.getmtime(p) for p in glob.glob(os.path.join(PRED_DIR, "*.jsonl")))
        if os.path.getmtime(CACHE) > newest:
            with open(CACHE) as f:
                return json.load(f)
    rows = load_rows()
    pairs = full_words(rows)
    names = [m for m, _, _, _ in MODELS] + [ablation_names(m)["visible"] for m, _, _, _ in MODELS]
    data = {"scores": compute(rows),
            "completion": {m: completion_rate(rows, m) for m in names},
            "restoration": {m: restoration_rate(rows, m, pairs) for m in names},
            "n_paired": len(pairs)}
    os.makedirs(RESULTS, exist_ok=True)
    with open(CACHE, "w") as f:
        json.dump(data, f, indent=1)
    return data


def available(data):
    """Models of MODELS with predictions on every reported dataset, in table order."""
    needed = [d for t in TIERS.values() for d in t]
    return [m for m, _, _, _ in MODELS if all(d in data["scores"].get(m, {}) for d in needed)]


def tier_avg(data, model, tier, metric="acc"):
    cols = TIERS[tier]
    return sum(data["scores"][model][d][metric] for d in cols) / len(cols)
