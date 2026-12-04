# CEUS manuscript

`manuscript.tex` is the paper for *Computers, Environment and Urban Systems*,
written with Elsevier's `elsarticle` class (review mode, author–year citations,
`elsarticle-harv` BibTeX style). References live in `references.bib`.

Build:

```powershell
latexmk -pdf -interaction=nonstopmode manuscript.tex
```

## Markers in the draft

- Red `[PENDING: …]` — numbers or text that depend on the production label
  build (`src/urban_intervention/causal`) and the representation runs. Some
  markers quote pilot values for orientation; replace them, do not cite them.
- Blue `[TODO: …]` — declarations, data licence and author information.

## Evidence behind the numbers already in the text

| Section | Source |
|---|---|
| 3.2 POI audit, Table 1 | raw Amap sources (`E:\Data\高德poi数据`) and the curated POI panel |
| 3.1 treated-cell counts | `treatment_unit_list.parquet` with the 3×3 ownership rule |
| 7.1 and Table 2 | `outputs/response_ceiling_diagnostics/20261123T075424Z` and `20261123T082240Z` |
| 7.1 control-set agreement, year −1 gap | `outputs/matched_label_pilot/20261126_500m` |
| 7.2–7.3 pilot values in markers | `outputs/matched_label_pilot/20261127_500m` |

## References to verify before submission

Entries with `note = {[to verify]}` in `references.bib` were cited from memory:
Abadie & Imbens (2011), Abadie et al. (2023), Austin (2010), Bertrand et al.
(2004), Bolstad et al. (2003), Brown et al. (2025, author list), Butts (2021),
Gendron-Carrier et al. (2022), Goodman-Bacon (2021), Rambachan & Roth (2023),
Román et al. (2018), Roth et al. (2023), Stuart (2010), Zha et al. (2003).
Remove the note once volume, pages and DOI are confirmed.
