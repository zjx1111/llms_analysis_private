#!/bin/bash
# Multi-GPU parallel processing script (uses try_20250315_multigpu_auto.py)
# Usage: ./run_multigpu.sh <OUTPUT_FOLDER> [GPU_IDS] [--model_id MODEL_PATH]
# Example: ./run_multigpu.sh answers_20251218_multigpu_auto
# Example: ./run_multigpu.sh my_run "0,1,2,3,4,5,6,7"
# Example: ./run_multigpu.sh my_run "0,1,2,3" --model_id /path/to/model

OUTPUT_FOLDER="${1:?Usage: $0 <OUTPUT_FOLDER> [GPU_IDS] [--model_id MODEL_PATH]}"
shift || true

GPU_IDS="1,2,3,4,5"
MODEL_ID=""

while [ $# -gt 0 ]; do
    case "$1" in
        --model_id)
            MODEL_ID="$2"
            shift 2
            ;;
        *)
            GPU_IDS="$1"
            shift
            ;;
    esac
done

echo "=========================================="
echo "Multi-GPU Survey Generation"
echo "=========================================="
echo "Output folder: $OUTPUT_FOLDER"
echo "GPUs: $GPU_IDS"
echo "=========================================="

export CUDA_VISIBLE_DEVICES=$GPU_IDS
export TOKENIZERS_PARALLELISM=false
export HF_DISABLE_TELEMETRY=1

mkdir -p /data/jingxuanzhang/dating/logs

echo "[$(date)] Starting multi-GPU processing (auto batch size)..."
if [ -n "$MODEL_ID" ]; then
    python /data/jingxuanzhang/dating/generate_llm_answers.py "$OUTPUT_FOLDER" --model_id "$MODEL_ID"
else
    python /data/jingxuanzhang/dating/generate_llm_answers.py "$OUTPUT_FOLDER"
fi

echo "[$(date)] Job finished."

