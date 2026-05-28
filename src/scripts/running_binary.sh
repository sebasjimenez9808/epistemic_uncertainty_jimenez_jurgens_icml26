#!/usr/bin/env bash
# Sequential DeepEnsemble sweep on `binary_data` across many seeds.
# Drives the binary-classification figures used in the paper.
#
# Invoke from the repository root:
#   bash scripts/running_binary.sh
set -e

models=("DeepEnsemble")
seeds=(7 2024 123 999 50 100 150 200 250 300 350 400 450 500 550 600 650 700 750)

DATASET="binary_data"
MODEL_TYPE="mlp"
ACCELERATOR="cpu"
DEVICES=1
LR=0.009
BATCH_SIZE=64
MAX_EPOCHS=1000

for model in "${models[@]}"; do
  for seed in "${seeds[@]}"; do
    log_file="${model}_seed${seed}.out"
    echo "Running model=${model}, seed=${seed}"
    python scripts/run_experiment.py \
        --model "$model" --model_type "$MODEL_TYPE" --dataset "$DATASET" \
        --accelerator "$ACCELERATOR" --devices "$DEVICES" \
        --learning_rate "$LR" --batch_size "$BATCH_SIZE" --max_epochs "$MAX_EPOCHS" \
        --seed_train "$seed" --prediction_samples 10 \
        > "$log_file" 2>&1
    echo "Finished model=${model}, seed=${seed}"
  done
done
