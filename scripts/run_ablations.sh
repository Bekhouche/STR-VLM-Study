#!/bin/bash
# Ablation runs of the paper (Tables 7 and 9), with `tysirai evaluate` and one changed node argument:
#   keep-ratio input for the 19 specialized STR models (all 18 datasets);
#   two prompts for the 5 general VLMs: "visible" on incomplete and incomplete-ori, "multiword" on multi-words and SVT.
# Each run goes to its own run store, runs/<model>__<kind>; import them with scripts/import_runs.py.
#
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_ablations.sh [keepratio|prompts]   # both by default
set -u
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
which=${1:-all}

run() {  # run <tag> <arguments of tysirai evaluate>
  local tag=$1; shift
  if ls runs/$tag/*/run.json >/dev/null 2>&1; then echo "skip $tag (done)"; return; fi
  echo "$(date +%T) $tag"
  TYSIRAI_RUNS=runs/$tag tysirai evaluate "$@" --protocol str/benchmark@v1 --device cuda --json > /dev/null
}

if [ "$which" = all ] || [ "$which" = keepratio ]; then
  for m in VGG-CTC-STR@v1 CRNN-STR@v1 VGG-BiLSTM-CTC-STR@v1 ResNet-CTC-STR@v1 CRNN-MJST-STR@v1 PBBN-CTC-MJST-STR@v1 PBBN-BiLSTM-MJST-STR@v1 ResNet-TEncoder-SRN-STR@v1 \
      TPS-ResNet-BiLSTM-CTC-STR@v1 TPS-ResNet-BiLSTM-Attn-STR@v1 TPS-ResNet-BiLSTM-Attn-CS-STR@v1 MORAN-STR@v1 \
      DAN-STR@v1 ABINet-Synth-STR@v1 MGP-STR-Base-STR@v1 CLIP4STR-B-Synth-STR@v1 PARSeq-STR@v1 MAERec-B-STR@v1; do
    run "${m}__keepratio" tysirai/$m --set processing.keep_ratio=true
  done
  run "ASTER-STR@v1__keepratio" tysirai/ASTER-STR@v1 --set preprocessing.keep_ratio=true  # ASTER's node is named differently
fi

if [ "$which" = all ] || [ "$which" = prompts ]; then
  VISIBLE="Transcribe exactly the characters visible in this image, even if the word is cut off. Reply with only those characters."
  MULTI="What text is written in this image? It may contain more than one word. Reply with only the text, nothing else."
  for m in Qwen3-VL-2B-STR@v1 Qwen3-VL-8B-STR@v2 Qwen2.5-VL-7B-STR@v2 LLaVA-NeXT-Mistral-7B-STR@v2 InternVL3-8B-STR@v2; do
    run "${m}__visible" tysirai/$m --datasets incomplete,incomplete-ori --set "prompt.text=$VISIBLE"
    run "${m}__multiword" tysirai/$m --datasets multi-words,SVT --set "prompt.text=$MULTI"
  done
fi
