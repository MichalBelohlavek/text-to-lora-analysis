"""Draw the README's figures and fill its tables from the files in results/.

    python scripts/readme_assets.py           # rewrite the figures and the tables
    python scripts/readme_assets.py --check   # fail if a table in the README is out of date
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
ARMS = {"aligned": "the right description", "paraphrase": "another description of the task",
        "mean_adapter": "one average adapter for all tasks", "null": "an empty description",
        "random": "random characters", "swapped": "a description of another task"}
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e3e3e3", "#ffffff"
BLUE, ORANGE = "#257de0", "#f47230"


def scores():
    return pd.read_parquet(R / "exp00_level0_behavioural/scores.parquet").pivot(index="task", columns="arm", values="score")


def seen_in_training():
    d = pd.read_csv(R / "task_split.csv")
    return d.set_index("task").seen


def interval(x, draws=10_000):
    x = np.asarray(x)
    means = np.random.default_rng(0).choice(x, (draws, len(x))).mean(axis=1)
    return x.mean(), *np.percentile(means, [2.5, 97.5])


def gains():
    s, seen = scores(), seen_in_training()
    gain = s[list(ARMS)].sub(s["base"], axis=0)
    return {"seen": gain[seen[gain.index].to_numpy()], "unseen": gain[~seen[gain.index].to_numpy()]}


def cell(x):
    m, lo, hi = interval(x)
    return f"{m:+.1f} ({lo:+.1f} to {hi:+.1f})"


def table_gains():
    g = gains()
    lines = [f"| adapter made from | {len(g['seen'])} tasks seen in training | {len(g['unseen'])} unseen tasks |", "|---|---|---|"]
    lines += [f"| {name} | {cell(g['seen'][arm])} | {cell(g['unseen'][arm])} |" for arm, name in ARMS.items()]
    return lines


def table_direct():
    s = scores().dropna(subset=["oracle"])
    return ["| on the six unseen tasks with a trained adapter | points gained over the base model |", "|---|---|",
            f"| adapter generated from the description | {(s.aligned - s.base).mean():+.1f} |",
            f"| adapter trained directly on the task | {(s.oracle - s.base).mean():+.1f} |"]


def table_overlap():
    a = pd.read_parquet(R / "oracle_vs_oracle/agreement.parquet")
    a["ratio"] = a.subspace_overlap / a.overlap_null_mean
    names = {"oracle_a_vs_oracle_b": "two trained adapters, different seeds", "t2l_vs_oracle_a": "generated and trained, first seed",
             "t2l_vs_oracle_b": "generated and trained, second seed"}
    lines = ["| pair of adapters for the same task | overlap, as a multiple of chance |", "|---|---|"]
    return lines + [f"| {name} | {a[a['pair'] == key].ratio.median():.1f} |" for key, name in names.items()]


def table_facts():
    p = json.loads((R / "exp00_level0_parametric/summary.json").read_text())
    null = p["permutation_null"]
    size = pd.read_parquet(R / "level1_single_adapter/slots.parquet")
    head = pd.read_parquet(R / "exp06_head_decomposition/slots.parquet")
    return ["| quantity | value |", "|---|---|",
            f"| share of the variance between adapters that lies between tasks (intraclass correlation) | {null['observed']:.2f} |",
            f"| the same with task labels shuffled | {null['null_mean']:.3f} ± {null['null_sd']:.3f} |",
            f"| typical distance of an adapter from the average adapter, relative to the average's size | {p['mean_adapter_deviation']['median']:.2f} |",
            f"| size of the weight change relative to the weight itself, median | {size.relative_change.median():.2f} |",
            f"| cosine between the average adapter and the output for the average input of the decoder's last layer, median | {head.constant_vs_mean_cosine.median():.3f} |"]


TABLES = {"gains": table_gains, "direct": table_direct, "overlap": table_overlap, "facts": table_facts}


def fill(text):
    for name, table in TABLES.items():
        block = f"<!-- begin:{name} -->\n" + "\n".join(table()) + f"\n<!-- end:{name} -->"
        text, n = re.subn(rf"<!-- begin:{name} -->.*?<!-- end:{name} -->", lambda _: block, text, flags=re.S)
        if n != 1:
            sys.exit(f"README.md needs exactly one begin/end pair for {name}, found {n}")
    return text


def style(ax, title, subtitle, x0=0.0):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9.5, length=0)
    ax.set_axisbelow(True)
    ax.text(x0, 1.12, title, transform=ax.transAxes, fontsize=12.5, color=INK, weight="bold", va="bottom")
    ax.text(x0, 1.045, subtitle, transform=ax.transAxes, fontsize=9.5, color=INK2, va="bottom")


def figure_gains(plt):
    g = gains()
    fig, ax = plt.subplots(figsize=(8.6, 4.6), facecolor=SURFACE)
    y = np.arange(len(ARMS))[::-1]
    ax.axvline(0, color=INK2, lw=1.5, dashes=(4, 2.7), zorder=1.5)
    for group, color, off in (("seen", BLUE, 0.14), ("unseen", ORANGE, -0.14)):
        for yy, arm in zip(y, ARMS):
            m, lo, hi = interval(g[group][arm])
            ax.plot([lo, hi], [yy + off] * 2, color=color, lw=2, solid_capstyle="round")
            ax.plot(m, yy + off, "o", ms=9, color=color, mec=SURFACE, mew=1.6, zorder=3)
    ax.set_yticks(y, ARMS.values())
    ax.tick_params(axis="y", labelcolor=INK)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_xlabel("points of ROUGE gained over the base model", color=INK2, fontsize=9.5)
    ax.text(0, -0.62, "base model ", color=INK2, fontsize=8.5, ha="right", va="center")
    ax.set_ylim(-0.8, len(ARMS) - 0.5)
    handles = [plt.Line2D([], [], color=c, lw=2, marker="o", ms=8, mec=SURFACE) for c in (BLUE, ORANGE)]
    ax.legend(handles, [f"{len(g['seen'])} tasks seen in training", f"{len(g['unseen'])} unseen tasks"], frameon=False,
              fontsize=9.5, loc="upper center", bbox_to_anchor=(0.3, -0.15), ncol=2, labelcolor=INK)
    style(ax, "The adapters help on tasks the generator was trained on",
          "Mean gain by what the adapter was made from, with 95% bootstrap intervals over tasks.", x0=-0.42)
    return fig


def figure_layers(plt):
    d = pd.read_parquet(R / "exp00_level0_parametric/slots.parquet")
    fig, ax = plt.subplots(figsize=(8.6, 4.2), facecolor=SURFACE)
    for module, color, label in (("q_proj", BLUE, "query weights"), ("v_proj", ORANGE, "value weights")):
        m = d[d.module == module].sort_values("layer")
        ax.plot(m.layer, m.median_deviation_ratio, color=color, lw=2, marker="o", ms=7, mec=SURFACE, mew=1.4, label=label)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_ylim(0, None)
    ax.set_xlabel("layer of the base model", color=INK2, fontsize=9.5)
    ax.set_ylabel("distance from the average adapter\n(1 = as large as the average itself)", color=INK2, fontsize=9.5)
    ax.legend(frameon=False, fontsize=9.5, loc="lower left", labelcolor=INK)
    style(ax, "Adapters differ early in the network and agree late", "Median over 240 generated adapters, 30 tasks with 8 descriptions each.")
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    readme = ROOT / "README.md"
    old = readme.read_text()
    new = fill(old)
    if args.check:
        sys.exit("README.md tables are out of date, run scripts/readme_assets.py" if new != old else 0)
    readme.write_text(new)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (ROOT / "figures").mkdir(exist_ok=True)
    for name, draw in {"gains": figure_gains, "layers": figure_layers}.items():
        fig = draw(plt)
        fig.savefig(ROOT / f"figures/{name}.png", dpi=170, facecolor=SURFACE, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
