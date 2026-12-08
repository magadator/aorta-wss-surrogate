#!/bin/bash
# ==============================================================================
# run_train.slurm -- train the TASS surrogate GNN on an LCC H100/H200 node
#
# Usage:  sbatch run_train.slurm
#         squeue -u $USER
#         cat slurm-<jobid>.out
# ==============================================================================
#SBATCH --job-name=tass_surrogate_train
#SBATCH --partition=V4V32_CAS40M192_L
#SBATCH --account=gol_jfwe223_uksr
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

set -euo pipefail

echo "Job $SLURM_JOB_ID running on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv

# --- environment ---
# You're using a venv at envs/tass (not conda) -- venv's activate script is
# self-contained and works fine in a non-interactive sbatch shell, unlike
# `conda activate`, which needs `conda init` to have run in an interactive
# login shell first (sbatch shells are neither interactive nor login shells,
# so conda's shell hooks never get sourced -- this is a standard HPC gotcha,
# not something you did wrong).
module load ccs/conda/python-3.10.12
source "$SLURM_SUBMIT_DIR/envs/tass/bin/activate"

cd "$SLURM_SUBMIT_DIR"

python3 -c "import torch; print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available())"

# RAW_DIR points straight at your scratch data -- see chat for why this is
# passed as an override rather than edited into the Makefile.
#
# PATIENCE raised from the default 40 to 100: the last run's validation loss
# started rising almost immediately (best checkpoint was epoch 4 of 300) and
# patience=40 cut training off at epoch 44 -- before we can tell whether
# that's genuine early divergence or just noise from a 12-case val split.
# A higher patience buys a longer look at the curve without changing
# anything else about the model or data.
make train HIDDEN_DIM=128 N_LAYERS=12  RESULTS=results_h128_l12 \
    RAW_DIR=/pscratch/cbr285_uksr/Gokul/surrogate/TASS_final \
    EPOCHS=300 \
    LAMBDA_SMOOTH=0.005 \
    PATIENCE=100

make evaluate RAW_DIR=/pscratch/cbr285_uksr/Gokul/surrogate/TASS_final

# Sanity check: does the saved checkpoint even fit the geometries it was
# TRAINED on? If train-split R2/rel-L2 here are also bad, the problem is
# underfitting in general (needs more epochs/capacity), not just failure
# to generalize to unseen shapes. If train-split looks good but the normal
# `make evaluate` above still looks bad, that confirms it's specifically a
# shape-generalization gap (motivating the PCA/SSM synthetic-geometry work).
make evaluate RAW_DIR=/pscratch/cbr285_uksr/Gokul/surrogate/TASS_final SPLIT=train
