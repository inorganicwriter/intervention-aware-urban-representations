#!/usr/bin/env bash
# Token-fusion response model: pretraining table, the full model and its ablations, evaluation.
#
# Run from the project root on the GPU server, after run_streetview_server.sh
# (needs data/active/cell_inputs with neighbours.parquet, targets.parquet,
# alphaearth.parquet and streetview.parquet, plus the panels for step 1):
#   bash scripts/representation/run_station_model_server.sh [ensemble]
# Default: ensemble=3.
#
# Steps (each is skipped when its output exists):
#   1. build_pretrain_table.py -> data/active/pretrain_inputs/{city}.parquet
#   2. train_station_model.py  -> outputs/representation/station_model/{variant}
#        full           AlphaEarth + street view + pretraining + pseudo-treated cells + 3 estimators
#        no_pretrain    without step-1 pretraining
#        no_streetview  without street view
#        sv_shuffled    street view of another station of the same city (negative control)
#        match_only     only the matching labels as targets (single estimator)
#        no_placebo     pseudo-treated loss weight 0 (no bias separation)
#   3. run_cell_eval.py        -> outputs/representation/cell_eval/station_model
set -euo pipefail
cd "$(dirname "$0")/../.."
ENSEMBLE=${1:-3}
PYTHON=${PYTHON:-python}
export PYTHONPATH=src PYTHONIOENCODING=utf-8
CELLS=data/active/cell_inputs
PRE=data/active/pretrain_inputs
M=outputs/representation/station_model
C=outputs/representation/cell_model

for f in neighbours targets alphaearth streetview; do
  [ -f "$CELLS/$f.parquet" ] || { echo "missing $CELLS/$f.parquet" >&2; exit 1; }
done
"$PYTHON" -u scripts/representation/build_pretrain_table.py --out "$PRE"

train() {  # name, extra args
  local name=$1; shift
  [ -f "$M/$name/oof.parquet" ] && return 0
  rm -rf "$M/$name"
  "$PYTHON" -u scripts/representation/train_station_model.py --cells "$CELLS" --ensemble "$ENSEMBLE" \
    --out "$M/$name" "$@"
}
train full          --inputs alphaearth streetview --pretrain "$PRE"
train no_pretrain   --inputs alphaearth streetview
train no_streetview --inputs alphaearth --pretrain "$PRE"
train sv_shuffled   --inputs alphaearth streetview --pretrain "$PRE" --shuffle-streetview
train match_only    --inputs alphaearth streetview --pretrain "$PRE" --estimators match
train no_placebo    --inputs alphaearth streetview --pretrain "$PRE" --fake-weight 0

EXTERNAL=() EMBEDDING=()
for v in full no_pretrain no_streetview sv_shuffled match_only no_placebo; do
  EXTERNAL+=("station[$v]=$M/$v/oof.parquet" "station_tau[$v]=$M/$v/oof_tau.parquet")
done
EMBEDDING+=("z_station[full]=$M/full/embeddings.parquet" "z_station[no_streetview]=$M/no_streetview/embeddings.parquet")
# The earlier MLP model, when run_streetview_server.sh has produced it.
for v in state_ae state_ae_sv; do
  for d in "$C/${v}_e"*; do
    if [ -f "$d/oof.parquet" ]; then
      EXTERNAL+=("mlp[$v]=$d/oof.parquet")
      EMBEDDING+=("z_mlp[$v]=$d/embeddings.parquet")
      break
    fi
  done
done

"$PYTHON" -u scripts/representation/run_cell_eval.py --cells "$CELLS" \
  --baselines train_mean "ridge[state+treatment]" "knn[state]" "x_learner[state+treatment]" \
    "lightgbm[state+treatment]" "lightgbm[state+treatment+alphaearth]" \
    "lightgbm[state+treatment+alphaearth+streetview]" \
  --external "${EXTERNAL[@]}" --embedding "${EMBEDDING[@]}" \
  --out outputs/representation/cell_eval/station_model
echo "done: outputs/representation/cell_eval/station_model/summary.csv"
