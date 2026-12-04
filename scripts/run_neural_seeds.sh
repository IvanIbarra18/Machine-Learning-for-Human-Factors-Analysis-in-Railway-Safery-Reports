#!/bin/bash
# Runs the four neural network notebooks for each seed given, in order:
# FT-Transformer -> BERT -> fusion -> cross-attention fusion (the fusions need that seed's FT and BERT checkpoints).
# Each run is a copy of the notebook with TRAIN_SEED set and GPU = 0 (the one GPU a Slurm job gets).
# The copies are saved as notebooks/run_<notebook>_seed<seed>.ipynb with their outputs (not committed).
# A notebook whose results already exist for that seed is skipped, so an interrupted run can just be started again.
# Smaller GPU? Set BATCH_SIZE and ACCUMULATE for BERT, e.g. BATCH_SIZE=4 ACCUMULATE=4 (still 16 reports per update).
# Usage (from the repo root): bash scripts/run_neural_seeds.sh 43 44
set -e
cd "$(dirname "$0")/../notebooks"

# Where each notebook saves its results.
declare -A RESULTS=(
  [fttransformer]=tabular_only
  [text_transformer]=text_only
  [fusion]=fusion_frozen
  [fusion_cross_attention]=fusion_cross_attention
)

for SEED in "$@"; do
  for NB in fttransformer text_transformer fusion fusion_cross_attention; do
    if [ -f "../results/seeds/${RESULTS[$NB]}/seed_${SEED}.csv" ]; then
      echo "$(date '+%H:%M:%S')  seed ${SEED}: ${NB} already done, skipping"
      continue
    fi
    OUT="run_${NB}_seed${SEED}.ipynb"
    sed -e "s/TRAIN_SEED = 42/TRAIN_SEED = ${SEED}/" -e "s/GPU = 1/GPU = 0/" \
        -e "s/BATCH_SIZE = 16/BATCH_SIZE = ${BATCH_SIZE:-16}/" -e "s/ACCUMULATE = 1/ACCUMULATE = ${ACCUMULATE:-1}/" \
        "${NB}.ipynb" > "$OUT"
    echo "$(date '+%H:%M:%S')  seed ${SEED}: ${NB} started"
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$OUT"
    echo "$(date '+%H:%M:%S')  seed ${SEED}: ${NB} done"
  done
done
