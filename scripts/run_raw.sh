#!/bin/bash
# VLM runs with the raw answer kept (parser mode "strip": only surrounding white space removed,
# instead of "trim", which also removes " ' . , ! ? at both ends). All 18 datasets of str/benchmark@v1.
# Each run goes to runs/<model>__raw; import with scripts/import_runs.py.
#
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_raw.sh tysirai-model-ref
set -eu
cd "$(dirname "$0")/.."
source .venv/bin/activate
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
m=$1
tag="${m}__raw"
if ls runs/$tag/*/run.json >/dev/null 2>&1; then echo "skip $tag (done)"; exit 0; fi
echo "$(date +%T) start $tag on GPU $CUDA_VISIBLE_DEVICES"
TYSIRAI_RUNS=runs/$tag tysirai evaluate tysirai/$m --set parse.mode=strip --protocol str/benchmark@v1 --device cuda --json > logs_raw_${m}.json
echo "$(date +%T) done $tag"
