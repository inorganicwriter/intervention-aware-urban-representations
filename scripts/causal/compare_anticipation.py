"""Compare label releases built with different anticipation lengths A.

For every release (``name=release_dir``; the first is the reference, normally
A=1) and estimator, on first openings and the six primary outcomes:

* ``gates.csv``        - gate status and statistics side by side;
* ``event_time.csv``   - mean real label per event time, in sd of the
  reference's post labels (the event-study profile; A=0 shows whether the
  year before opening already moves);
* ``agreement.csv``    - per unit, the mean of post years 1-3: Pearson and
  Spearman with the reference, the ratio of means, and the number of shared
  units.

    python scripts/causal/compare_anticipation.py --out outputs/causal/anticipation_compare \
        a1=outputs/causal/labels_production/release \
        a0=outputs/causal/labels_a0/release a2=outputs/causal/labels_a2/release
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

PRIMARY = {"activity_log": "normalized", "daily_log": "normalized", "leisure_log": "normalized",
           "business_log": "normalized", "public_log": "normalized", "viirs_avg_asinh": "raw"}
KEYS = ["estimator", "outcome"]


def load(release: Path) -> pd.DataFrame:
    labels = pd.read_parquet(release / "labels.parquet")
    keep = labels["event_type"].eq("opening") & labels["outcome"].isin(list(PRIMARY))
    labels = labels.loc[keep]
    return labels.loc[labels["transform"].eq(labels["outcome"].map(PRIMARY))]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("releases", nargs="+", help="name=release_dir; the first is the reference")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    releases = {n: Path(p) for n, _, p in (r.partition("=") for r in args.releases)}
    ref_name = next(iter(releases))
    data = {name: load(path) for name, path in releases.items()}

    gates = []
    for name, path in releases.items():
        g = pd.read_csv(path / "gates.csv")
        g = g.loc[g["event_type"].eq("opening") & g["outcome"].isin(list(PRIMARY))
                  & g["transform"].eq(g["outcome"].map(PRIMARY)) & g["period_unit"].eq("year")]
        gates.append(g.assign(release=name))
    gates = pd.concat(gates, ignore_index=True)
    gates.to_csv(out / "gates.csv", index=False)

    ref = data[ref_name]
    sd = ref.loc[ref["kind"].eq("post")].groupby(KEYS)["label"].std().rename("sd")
    profiles = []
    for name, labels in data.items():
        mean = labels.groupby([*KEYS, "event_time"])["label"].mean().rename("mean").reset_index()
        mean = mean.join(sd, on=KEYS)
        profiles.append(mean.assign(release=name, mean_sd=mean["mean"] / mean["sd"]))
    profiles = pd.concat(profiles, ignore_index=True)
    profiles.to_csv(out / "event_time.csv", index=False)

    def unit_mean(labels):
        post = labels.loc[labels["kind"].eq("post") & labels["event_time"].isin([1, 2, 3])]
        return post.groupby([*KEYS, "unit_id"])["label"].mean()

    ref_units = unit_mean(ref)
    rows = []
    for name, labels in data.items():
        if name == ref_name:
            continue
        joined = pd.concat([ref_units.rename("ref"), unit_mean(labels).rename("alt")], axis=1).dropna()
        for key, part in joined.groupby(level=[0, 1]):
            rows.append({"release": name, "estimator": key[0], "outcome": key[1], "units": len(part),
                         "pearson": part["ref"].corr(part["alt"]),
                         "spearman": part["ref"].corr(part["alt"], method="spearman"),
                         "mean_ref": part["ref"].mean(), "mean_alt": part["alt"].mean(),
                         "ratio": part["alt"].mean() / part["ref"].mean()})
    agreement = pd.DataFrame(rows)
    agreement.to_csv(out / "agreement.csv", index=False)

    pd.set_option("display.width", 250)
    print(gates.pivot_table(index=KEYS, columns="release", values="status", aggfunc="first"))
    wide = profiles.loc[profiles["estimator"].eq("match")].pivot_table(
        index=["outcome", "release"], columns="event_time", values="mean_sd")
    print(wide.round(3))
    if not agreement.empty:
        print(agreement.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
