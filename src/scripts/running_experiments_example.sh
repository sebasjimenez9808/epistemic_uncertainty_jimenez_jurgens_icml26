#!/usr/bin/env bash
# Example parallel launcher for synthetic-data experiments.
# Runs several uncertainty models on `binary_data` across multiple seeds.
# Every run is launched in the background (nohup) and writes its own log.
#
# Invoke from the repository root:
#   bash scripts/running_experiments_example.sh
set -e

DATASET="binary_data"
MODEL_TYPE="mlp"
ACCELERATOR="cpu"
LR=0.009
BATCH_SIZE=64
MAX_EPOCHS=1000

# ---- MC Dropout ----------------------------------------------------------------
for seed in 42 43 44 45 46; do
  nohup python scripts/run_experiment.py \
      --model MCDropoutNet --model_type "$MODEL_TYPE" --dataset "$DATASET" \
      --accelerator "$ACCELERATOR" --devices 1 \
      --learning_rate "$LR" --batch_size "$BATCH_SIZE" --max_epochs "$MAX_EPOCHS" \
      --seed_train "$seed" --dropout_rate 0.1 \
      > "MCDropoutNet_seed${seed}.out" 2>&1 &
done

# ---- HMC -----------------------------------------------------------------------
nohup python scripts/run_experiment.py \
    --model HMCNet --model_type "$MODEL_TYPE" --dataset "$DATASET" \
    --accelerator "$ACCELERATOR" --devices 1 \
    --learning_rate "$LR" --batch_size "$BATCH_SIZE" --max_epochs "$MAX_EPOCHS" \
    --seed_train 42 \
    --steps_per_sample 500 --step_size 0.015 --burn 30 --tau 10.0 --samples_to_remove 10 \
    > "HMCNet_seed42.out" 2>&1 &

# ---- Laplace -------------------------------------------------------------------
nohup python scripts/run_experiment.py \
    --model LaplaceNet --model_type "$MODEL_TYPE" --dataset "$DATASET" \
    --accelerator "$ACCELERATOR" --devices 1 \
    --learning_rate "$LR" --batch_size "$BATCH_SIZE" --max_epochs "$MAX_EPOCHS" \
    --seed_train 42 \
    --prior_precision 1.0 --sigma_noise 0.1 \
    > "LaplaceNet_seed42.out" 2>&1 &

# ---- Variational-Inference ELBO (BNN) ------------------------------------------
for seed in 42 43 44 45 46; do
  nohup python scripts/run_experiment.py \
      --model ViELBONet --model_type "$MODEL_TYPE" --dataset "$DATASET" \
      --accelerator "$ACCELERATOR" --devices 1 \
      --learning_rate "$LR" --batch_size "$BATCH_SIZE" --max_epochs "$MAX_EPOCHS" \
      --seed_train "$seed" \
      --beta 10.0 --num_mc_samples_train 40 \
      > "ViELBONet_seed${seed}.out" 2>&1 &
done

wait
echo "All experiments completed."
