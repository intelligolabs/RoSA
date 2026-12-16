#!/bin/bash
# Train RoSA on one dataset with its final configuration, then evaluate the checkpoint.
#
# Usage (from anywhere):
#   bash scripts/main.sh <DOCCI|DCI|Sketchy|INSECT> [output_root]
#
# Data:   data/train/<DATASET>_train.json, data/test/<DATASET>_test.json
# Output: <output_root>/<DATASET>/<PARAM_STR>/   (default output_root: output)

set -e -o pipefail
cd "$(dirname "$0")/.."

if [ $# -lt 1 ]; then
    echo "Usage: bash scripts/main.sh <DOCCI|DCI|Sketchy|INSECT> [output_root]"
    exit 1
fi

DATASET="$1"
OUTPUT_ROOT="${2:-output}"

# ================= Shared configuration =================
MODEL="openai/clip-vit-base-patch16"
BG="hard"
BATCH_SIZE=16
# Override from the environment, e.g. INIT_LR=1e-5 WEIGHT_DECAY=0.1 bash scripts/main.sh INSECT output/INSECT_lr1e-5_wd0.1
INIT_LR="${INIT_LR:-5e-6}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.05}"

# ================= Per-dataset configuration =================
case ${DATASET} in
    "DOCCI")
        EPOCH=10
        LAM_FORE=0.1
        LAM_CONSISTENCY=0.05
        LAM_BACKGROUND=0.25
        ;;
    "DCI")
        EPOCH=10
        LAM_FORE=0.005
        LAM_CONSISTENCY=0.005
        LAM_BACKGROUND=0.1
        ;;
    "Sketchy")
        EPOCH=20
        LAM_FORE=0.005
        LAM_CONSISTENCY=0.07
        LAM_BACKGROUND=0.01
        ;;
    "INSECT")
        EPOCH=10
        LAM_FORE=0.2
        LAM_CONSISTENCY=0.2
        LAM_BACKGROUND=0.5
        ;;
    *)
        echo "Unknown dataset: ${DATASET}"
        exit 1
        ;;
esac

DATASET_PATH="data/train/${DATASET}_train.json"
TEST_JSON_PATH="data/test/${DATASET}_test.json"

PARAM_STR="F${LAM_FORE}_C${LAM_CONSISTENCY}_B${LAM_BACKGROUND}"
OUTPUT_PATH="${OUTPUT_ROOT}/${DATASET}/${PARAM_STR}"

# train.py names the checkpoint Long_<model>_<train_json basename>_<epoch>_<image_size>.pth
CKPT_NAME="Long_$(basename ${MODEL})_$(basename ${DATASET_PATH} .json)_${EPOCH}_224.pth"

mkdir -p "${OUTPUT_PATH}"

# ================= Stage 1: training =================
echo "=================================================================="
echo "[Stage 1 - Train] DS: ${DATASET} | Params: ${PARAM_STR} | epochs ${EPOCH} | lr ${INIT_LR} | wd ${WEIGHT_DECAY}"
echo "Path: ${OUTPUT_PATH}"
echo "=================================================================="

python train.py \
    --dataset "${DATASET_PATH}" \
    --model ${MODEL} \
    --output_dir "${OUTPUT_PATH}" \
    --epochs ${EPOCH} \
    --batch_size ${BATCH_SIZE} \
    --init_lr ${INIT_LR} \
    --min_lr 0 \
    --weight_decay ${WEIGHT_DECAY} \
    --new_max_token 248 \
    --image_size 224 \
    --num_workers 8 \
    --pin_mem \
    --lambda_foreground ${LAM_FORE} \
    --lambda_consistency ${LAM_CONSISTENCY} \
    --lambda_background ${LAM_BACKGROUND} \
    --seed 42 \
    --white_bg_type ${BG} \
    --wandb_name "${DATASET}_${PARAM_STR}"

# ================= Stage 2: evaluation =================
echo "[Stage 2 - Test] Checkpoint: ${OUTPUT_PATH}/${CKPT_NAME}"

python eval_retrieval.py \
    --dataset "${TEST_JSON_PATH}" \
    --ckpt "${OUTPUT_PATH}/${CKPT_NAME}" \
    --model B \
    --eval_batch_size 32 | tee "${OUTPUT_PATH}/eval.txt"

echo "Done: ${DATASET} ${PARAM_STR}"
