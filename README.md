# Learning How Cities Respond

**Intervention-Conditioned Urban Representations.** We estimate how each 500 m grid cell responds to the opening of a nearby metro station, using causal response labels, and learn representations that predict this response from the pre-opening state alone. Similarity in the representation means similar responses to the same intervention, not similar appearance.

```text
label(i, k, h) = observed outcome(i, k, h) - untreated counterfactual(i, k, h)
```

## Current state (2026-12-01)

- **Causal labels**: the design in [causal design](docs/research/causal_design.md) passed a 5-city pilot; the 44-city run is packaged for the server (`scripts/causal/package_label_inputs.py`, `scripts/causal/run_labels_server.sh`). Earlier labels are archived in `data/archive/superseded/`.
- **POI**: rebuilt from raw Amap records by type code for 2012–2024 and validated against the previous panel ([POI rebuild](docs/operations/poi_rebuild.md)).
- **Representation inputs**: migrated to the new treatment list (5,246 events) and audited.
- **Representation model**: cell-level model (S -> z, [z, T] -> six responses), inputs cut at opening-2, evaluated with the baselines on shared city folds ([design and results](docs/research/representation_learning.md), [runbook](docs/operations/representation_runbook.md)).
- **Paper**: `docs/paper/manuscript.tex` (CEUS, LaTeX). Results are placeholders until the labels are released.

Status and next steps: [current project status](docs/operations/current_project_status.md).

## Design in brief

| Item | Choice |
|---|---|
| Scope | 44 Chinese mainland metro cities, 2012–2024 |
| Unit | 500 m grid cell. Each station contributes its own cell and the 8 surrounding cells |
| Timing | 1-year anticipation counted as effect; 2 matching/baseline years; 1 held-out pre-trend year; post years 1–5 |
| Events | First openings (trained on); line additions at existing stations (estimated and reported, not trained on) |
| Outcomes | POI (activity and four functional groups), VIIRS night lights |
| Estimators | Two-stage matching, generalized synthetic control, matrix completion |
| Controls | Land cells ≥ 3 km from any current or future station (robustness 2 / 4 km) |
| Validity | Pseudo-treated never-treated cells pass through the identical pipeline; admission gates on bias, pre-trend, reliability and learnability |

## Repository

```text
src/urban_intervention/
  causal/           labels: POI rebuild, panels, units, estimators (GPU GSC/MC in gpu/), placebo, gates, release
  baselines/        traditional baselines for response prediction
  representation/   cell table (cells.py) and cell model (cell_model.py)
  pipelines/        source-specific data processing (POI)
scripts/
  causal/           run_causal.py (rebuild-poi, labels, gates, release), POI archive extraction
  baselines/        run_baselines.py
  representation/   training-bundle builder and representation utilities
docs/
  research/         causal design, representation learning, methods, literature
  operations/       data products and runbooks
  data/             data inventory and source catalogs
  paper/            manuscript
data/
  active/           current research assets
  staging/          rebuilt intermediates (e.g. staging/poi)
  archive/          raw sources and superseded assets
```

## Environment

Python 3.11 in the `mit` conda environment:

```powershell
conda env update -n mit -f environment.yml --prune
conda run -n mit python -m pip install -e ".[dev]"
conda run -n mit python -m pytest -q tests
```

Secrets are provided only through environment variables or the uncommitted `config.yaml`.

## Documentation

- [Project guide](docs/PROJECT_GUIDE.md): entry point and document authority
- [Causal design](docs/research/causal_design.md)
- [Representation learning](docs/research/representation_learning.md)
- [Data inventory](docs/data/data_inventory.md) and [data documentation](docs/data/README.md)
- [Operations](docs/operations/README.md)
