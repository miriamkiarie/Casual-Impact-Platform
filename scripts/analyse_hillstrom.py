"""Measure what two email campaigns changed, on the Hillstrom data (64,000 customers, randomly split in three).

Run: python scripts/analyse_hillstrom.py   (reads data/raw/hillstrom.csv, writes a table and docs/images/hillstrom.png)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from causal_impact.readout import difference_in_means, holm, split_check

ROOT = Path(__file__).resolve().parents[1]
CONTROL = "No E-Mail"
CAMPAIGNS = {"Mens E-Mail": "Men's email", "Womens E-Mail": "Women's email"}
OUTCOMES = {
    "visit": ("Visited the site", 100, " pts"),
    "conversion": ("Bought", 100, " pts"),
    "spend": ("Spend", 1, " $"),
}


def main() -> None:
    df = pd.read_csv(ROOT / "data/raw/hillstrom.csv")
    counts = df["segment"].value_counts()
    rows = []
    for arm, label in CAMPAIGNS.items():
        for col, (name, scale, unit) in OUTCOMES.items():
            e = difference_in_means(df.loc[df.segment == arm, col], df.loc[df.segment == CONTROL, col])
            rows.append((label, name, scale, unit, e))
    adjusted = holm([r[4].p_value for r in rows])

    lines = [
        f"Customers: {len(df):,}. Groups: " + ", ".join(f"{k} {v:,}" for k, v in counts.items()) + ".",
        f"Fair split check: p = {split_check(counts.tolist()):.2f} (below 0.001 would mean the split went wrong).",
        "",
        "| Campaign | Outcome | With email | Without | Change | 95% range | Adjusted p |",
        "|---|---|---|---|---|---|---|",
    ]
    for (label, name, s, unit, e), p in zip(rows, adjusted, strict=True):
        shown = "< 0.001" if p < 0.001 else f"{p:.3f}"
        lines.append(
            f"| {label} | {name} | {e.treated * s:.2f} | {e.control * s:.2f} | {e.difference * s:+.2f}{unit} "
            f"| {e.lower * s:+.2f} to {e.upper * s:+.2f} | {shown} |"
        )
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "hillstrom.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    fig, axes = plt.subplots(1, 3, figsize=(11, 2.8))
    for ax, (col, (name, s, _unit)) in zip(axes, OUTCOMES.items(), strict=True):
        for y, (*_, e) in enumerate(r for r in rows if r[1] == name):
            err = [[(e.difference - e.lower) * s], [(e.upper - e.difference) * s]]
            ax.errorbar(e.difference * s, y, xerr=err, fmt="o", color="#257de0", capsize=4)
        ax.axvline(0, color="#8c8c8c", lw=1)
        ax.set(yticks=[0, 1], ylim=(-0.6, 1.6), title=f"{name}: change{' ($)' if col == 'spend' else ' (points)'}")
        ax.set_yticklabels(CAMPAIGNS.values() if ax is axes[0] else [])
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "docs/images/hillstrom.png", dpi=130, metadata={"Software": None})


if __name__ == "__main__":
    main()
