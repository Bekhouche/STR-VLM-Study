#!/bin/bash
# Latency and peak GPU memory of the 26 models of the main tables (Table A.x, complexity), with
# `tysirai benchmark-latency`: 200 IIIT5K crops, one at a time, after 10 warm-up crops. The paper used one NVIDIA L4.
# Output: results/latency/<model>.json, merged into results/latency_tysirai.json.
#
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_latency.sh
set -u
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}  # with one thread per core, VLM generation slows down on a shared CPU
mkdir -p results/latency
for m in VGG-CTC-STR@v1 CRNN-STR@v1 VGG-BiLSTM-CTC-STR@v1 ResNet-CTC-STR@v1 CRNN-MJST-STR@v1 PBBN-CTC-MJST-STR@v1 PBBN-BiLSTM-MJST-STR@v1 ResNet-TEncoder-SRN-STR@v1 \
    TPS-ResNet-BiLSTM-CTC-STR@v1 TPS-ResNet-BiLSTM-Attn-STR@v1 TPS-ResNet-BiLSTM-Attn-CS-STR@v1 ASTER-STR@v1 \
    MORAN-STR@v1 DAN-STR@v1 ABINet-Synth-STR@v1 MGP-STR-Base-STR@v1 CLIP4STR-B-Synth-STR@v1 PARSeq-STR@v1 \
    MAERec-B-STR@v1 Florence-2-large-STR@v1 GOT-OCR-2.0-STR@v1 Qwen3-VL-2B-STR@v1 Qwen3-VL-8B-STR@v2 \
    Qwen2.5-VL-7B-STR@v2 LLaVA-NeXT-Mistral-7B-STR@v2 InternVL3-8B-STR@v2; do
  out=results/latency/${m%@*}.json
  [ -s $out ] && continue
  echo "$(date +%T) $m"
  tysirai benchmark-latency tysirai/$m --device cuda > $out.tmp && mv $out.tmp $out
done
python - <<'EOF'
import glob, json
merged = {}
for f in sorted(glob.glob("results/latency/*.json")):
    j = json.load(open(f))
    merged[j["model"]] = j
json.dump(merged, open("results/latency_tysirai.json", "w"), indent=1)
print(len(merged), "models -> results/latency_tysirai.json")
EOF
