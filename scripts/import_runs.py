"""Import the ablation runs of scripts/run_ablations.sh (runs/<TysirAI name>__<kind>/<run id>/) into the format
of this study: predictions/tysirai_<study model>__<keepratio|visible|multiword>.jsonl.

    python scripts/import_runs.py [runs folder]
"""
import glob
import json
import os
import sys

import paper_data as pd
from collect_board import NAMES, import_folder

RUNS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(pd.ROOT, "runs")

for tag in sorted(os.listdir(RUNS)):
    name, kind = tag.rsplit("__", 1)
    runs = [os.path.dirname(p) for p in glob.glob(os.path.join(RUNS, tag, "*", "run.json"))
            if json.load(open(p)).get("status") == "complete"]
    assert len(runs) == 1, f"{tag}: {len(runs)} complete runs"
    import_folder(os.path.join(runs[0], "predictions"), f"{NAMES[name]}__{kind}", require_all=kind == "keepratio")
