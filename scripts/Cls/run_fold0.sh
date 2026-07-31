#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
GPU_ID="${GPU_ID:-0}"
FOLD=0

DATASETS=("CAMELYON16" "NSCLC")
SHOTS=(4 8 16)

for dataset in "${DATASETS[@]}"; do
    config="Cls/${dataset}/MIND/MIND.yaml"

    if [[ "${dataset}" == "CAMELYON16" ]]; then
        seed=1024
        split="splits/4foldcls/camelyon16/fold${FOLD}.csv"
    else
        seed=2025
        split="splits/4foldcls/tcga_nsclc/fold${FOLD}.csv"
    fi

    if [[ ! -f "${config}" ]]; then
        echo "Missing config: ${config}" >&2
        exit 1
    fi

    if [[ ! -f "${split}" ]]; then
        echo "Missing split: ${split}" >&2
        exit 1
    fi

    for shot in "${SHOTS[@]}"; do
        echo "Running MIND: dataset=${dataset}, fold=${FOLD}, shot=${shot}, seed=${seed}"

        "${PYTHON_BIN}" train.py \
            --stage=train \
            --config="${config}" \
            --task=cls \
            --gpus="${GPU_ID}" \
            --fold="${FOLD}" \
            --seed="${seed}" \
            --n_shot="${shot}"

        "${PYTHON_BIN}" train.py \
            --stage=test \
            --config="${config}" \
            --task=cls \
            --gpus="${GPU_ID}" \
            --fold="${FOLD}" \
            --seed="${seed}" \
            --n_shot="${shot}"
    done
done
