#!/bin/bash
# ASTER at the board input size (32x128) and at the input size of the aster.pytorch test script (64x256), on the
# classic sets: the gap to the aster.pytorch README stated in the Methods section.
#
#   CUDA_VISIBLE_DEVICES=0 bash scripts/check_aster_input.sh      # -> results/aster_input/{32x128,64x256}.json
set -u
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
mkdir -p results/aster_input
for v in 32x128 64x256; do
  extra=(); [ $v = 64x256 ] && extra=(--set "preprocessing.image_size=[64,256]")
  TYSIRAI_RUNS=runs_checks/aster_$v tysirai evaluate tysirai/ASTER-STR@v1 --protocol str/benchmark@v1 \
    --datasets IIIT5K,SVT,IC03,IC13,IC15,SVTP,CUTE80 --device cuda --json "${extra[@]}" > results/aster_input/$v.json
done
python - <<'EOF'
import json
for v in ("32x128", "64x256"):
    j = json.load(open(f"results/aster_input/{v}.json"))
    print(v, {d: round(100 * s["word_accuracy"], 1) for d, s in j["datasets"].items()})
EOF
