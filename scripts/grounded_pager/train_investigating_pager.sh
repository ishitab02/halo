#!/usr/bin/env bash
# Train the Investigating Pager LoRA on one GPU inside the Halo image and merge it into the base model. The merged
# model is <out>/merged, the directory investigation_eval_local.py --model takes.
# Usage, from the checkout root: bash scripts/grounded_pager/train_investigating_pager.sh <output directory>
set -euo pipefail

config=examples/sft/qwen3/qwen3-4b-investigating-pager-sft-lora.yaml
out=${1:?usage: train_investigating_pager.sh <output directory outside the checkout>}
mkdir -p "$out"
out=$(cd "$out" && pwd -P)
case "$out/" in
"$(pwd -P)"/*) echo "output directory $out is inside the checkout; pass one outside it" >&2 && exit 1 ;;
esac

python scripts/training/sft.py "$config" --output_dir="$out/sft-lora" --report_to=none
# Halo saves the adapter in each epoch's checkpoint-<step> directory; the last step is the finished run.
adapter=$(find "$out/sft-lora" -path "*/checkpoint-*/adapter_model.safetensors" | sort -V | tail -1)
[ -n "$adapter" ] || { echo "no adapter_model.safetensors under $out/sft-lora" >&2 && exit 1; }
python scripts/after_training/merge_peft_adapters.py --adapter_dir "$(dirname "$adapter")" --output_dir "$out/merged"
echo "merged model: $out/merged"
