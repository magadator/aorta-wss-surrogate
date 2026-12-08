#!/bin/bash
#SBATCH --job-name=tass_seed
#SBATCH --partition=V4V32_SKY32M192_L
#SBATCH --account=gol_jfwe223_uksr
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

set -euo pipefail
module load ccs/conda/python-3.10.12
source "$SLURM_SUBMIT_DIR/envs/tass/bin/activate"
cd "$SLURM_SUBMIT_DIR"

OUT=results_h${HID}_l${LAY}_s${SEED}

make train RAW_DIR=/pscratch/cbr285_uksr/Gokul/surrogate/TASS_final \
    PROC_DIR=data/processed RESULTS=$OUT EPOCHS=300 PATIENCE=100 \
    LAMBDA_SMOOTH=0.005 HIDDEN_DIM=$HID N_LAYERS=$LAY SEED=$SEED

make evaluate CHECKPOINT=$OUT/last_model.pt RESULTS=$OUT SPLIT=test
make evaluate CHECKPOINT=$OUT/last_model.pt RESULTS=$OUT SPLIT=train
