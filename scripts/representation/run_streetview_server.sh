#!/usr/bin/env bash
# Street-view features, the per-cell street-view table, and the model variants that use it.
#
# Run from the project root on the server (needs data/active/cell_inputs and the
# panorama index; the panoramas are read from their source paths in the index):
#   bash scripts/representation/run_streetview_server.sh [backbone] [ensemble]
# Defaults: backbone=dinov2_vitb14, ensemble=5.
#
# Steps (each is skipped or resumed when its output exists):
#   1. extract_streetview_features.py -> data/active/streetview_features/{city}.parquet
#   2. build_streetview_table.py      -> data/active/cell_inputs/streetview.parquet
#   3. train_cell_model.py            -> outputs/representation/cell_model/{variant}
#        state_ae          tabular + AlphaEarth (reference, same settings)
#        state_ae_sv       + street view
#        state_ae_sv_shuf  + street view shuffled across stations of a city (negative control)
#   4. run_cell_eval.py               -> outputs/representation/cell_eval/streetview
set -euo pipefail
cd "$(dirname "$0")/../.."
BACKBONE=${1:-dinov2_vitb14}
ENSEMBLE=${2:-5}
PYTHON=${PYTHON:-python}
export PYTHONPATH=src PYTHONIOENCODING=utf-8
CELLS=data/active/cell_inputs
FEATURES=data/active/streetview_features
M=outputs/representation/cell_model

"$PYTHON" -u scripts/collection/extract_streetview_features.py \
  --index data/active/streetview_grid/streetview_server_index.parquet \
  --cells "$CELLS/cells.parquet" --out "$FEATURES" --backbone "$BACKBONE"
"$PYTHON" -u scripts/representation/build_streetview_table.py --features "$FEATURES" --cells "$CELLS"

train() {  # name, extra args
  local name=$1; shift
  [ -f "$M/$name/oof.parquet" ] && return 0
  rm -rf "$M/$name"
  "$PYTHON" -u scripts/representation/train_cell_model.py --ensemble "$ENSEMBLE" --out "$M/$name" "$@"
}
train state_ae_e$ENSEMBLE --inputs state alphaearth
train state_ae_sv_e$ENSEMBLE --inputs state alphaearth streetview
train state_ae_sv_shuf_e$ENSEMBLE --inputs state alphaearth streetview --shuffle-streetview

"$PYTHON" -u scripts/representation/run_cell_eval.py --baselines train_mean "lightgbm[state+treatment+alphaearth]" "lightgbm[state+treatment+alphaearth+streetview]" \
  --external "model[S+T+AE]=$M/state_ae_e$ENSEMBLE/oof.parquet"              "model[S+T+AE+SV]=$M/state_ae_sv_e$ENSEMBLE/oof.parquet"              "model[S+T+AE+SV shuffled]=$M/state_ae_sv_shuf_e$ENSEMBLE/oof.parquet"   --embedding "z[S+T+AE]=$M/state_ae_e$ENSEMBLE/embeddings.parquet"               "z[S+T+AE+SV]=$M/state_ae_sv_e$ENSEMBLE/embeddings.parquet"   --out outputs/representation/cell_eval/streetview
echo "done: outputs/representation/cell_eval/streetview/summary.csv"
