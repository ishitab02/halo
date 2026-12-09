#!/usr/bin/env bash
# Builds the v5b Investigating Pager SFT file. The scripted rows are regenerated here; the teacher rows came from an
# API and are inputs, published with the dataset. Earlier files take precedence for an incident seen twice.
# Usage: build_investigation_v5.sh [--no_bank] OUT_DIR V3_TEACHER NEW_TEACHER_A NEW_TEACHER_B BANK_DIR ULTRACHAT_JSONL
#   --no_bank         leave out the OpenRCA Bank traces (CC BY-NC 4.0); BANK_DIR is then not read
#   V3_TEACHER        the 474 kept gpt-oss-120b rows of v3, checked against V3_TEACHER_SHA256
#   NEW_TEACHER_A/B   sft-train-seed0-n300-s0.jsonl and sft-train-seed300-n300-s0.jsonl
#   BANK_DIR          OpenRCA Bank download holding record.csv and the training days' telemetry, never 2021_03_04
#   ULTRACHAT_JSONL   the first 1,200 rows of HuggingFaceH4/ultrachat_200k train_sft, as {"id", "messages"}
set -euo pipefail

V3_TEACHER_SHA256=098c34ccbcd4d0f029048cffbb29bd2378aaf1717f46edcfb2356a081d19ee80

bank=1
if [ "${1:-}" = "--no_bank" ]; then
    bank=0
    shift
fi
if [ "$#" -ne 6 ]; then
    sed -n '4,9p' "$0" >&2
    exit 2
fi
out=$1 v3_teacher=$2 new_teacher_a=$3 new_teacher_b=$4 bank_dir=$5 ultrachat=$6
here=$(cd "$(dirname "$0")" && pwd)

if [ "$(shasum -a 256 "$v3_teacher" | cut -d' ' -f1)" != "$V3_TEACHER_SHA256" ]; then
    echo "$v3_teacher is not the 474-row v3 teacher file (sha256 $V3_TEACHER_SHA256)" >&2
    exit 2
fi
if [ "$bank" = 1 ] && [ -e "$bank_dir/telemetry/2021_03_04" ]; then
    echo "$bank_dir holds 2021_03_04, the development day; point BANK_DIR at a copy without it" >&2
    exit 2
fi
mkdir -p "$out"

python3 "$here/investigation_demonstrator.py" --split train --first_seed 2000 --n 600 --out "$out"
python3 "$here/investigation_demonstrator.py" --split train_shared --n 500 --out "$out"
python3 "$here/investigation_demonstrator.py" --split train_metrics --n 600 --out "$out"
parts=(
    "$v3_teacher" "$new_teacher_a" "$new_teacher_b"
    "$out/sft-demonstrator-train-seed2000-n600.jsonl"
    "$out/sft-demonstrator-train_shared-seed100000-n500.jsonl"
    "$out/sft-demonstrator-train_metrics-seed200000-n600.jsonl"
)
name=investigation_sft_mixed_v5b_no_bank
if [ "$bank" = 1 ]; then
    python3 "$here/openrca_slice.py" --data_dir "$bank_dir" --limit 200 --out "$out/openrca_bank_train_rows.jsonl"
    python3 "$here/openrca_traces.py" --rows "$out/openrca_bank_train_rows.jsonl" --out "$out"
    parts+=("$out/sft-openrca-openrca_bank_train_rows.jsonl")
    name=investigation_sft_mixed_v5b
fi

python3 "$here/investigation_sft_data.py" --one_trace_per_incident --teacher "${parts[@]}" \
    --general "$ultrachat" --general_source ultrachat_200k \
    --out "$out/$name.jsonl" --meta_out "$out/${name}_meta.jsonl"
