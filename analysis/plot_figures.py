"""Plot the experimental comparisons for Figures 3–6 from their source tables."""

import argparse
import csv
from pathlib import Path
from statistics import mean

from paper_tables import ENVIRONMENTS, METHODS, MODELS

COLORS = ("#8b9dac", "#c9b9a1", "#617a93", "#a0b4a0", "#b74839")


def read_table(folder, number):
    with (folder / f"table{number}.csv").open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def plot_gains(plt, folder):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    metrics = [(3, "Success-rate gain (percentage points)"), (5, "Mean-score gain")]
    for row, (number, unit) in enumerate(metrics):
        scores = {(r["model"], r["environment"], r["method"]): float(r["mean"])
                  for r in read_table(folder, number)}
        for ax, model in zip(axes[row], MODELS):
            over_mean, over_best = [], []
            for env in ENVIRONMENTS:
                baselines = [scores[model, env, method] for method in METHODS[:-1]]
                clear = scores[model, env, "CLEAR"]
                over_mean.append(clear - mean(baselines))
                over_best.append(clear - max(baselines))
            for values, offset, label, color in [(over_mean, -.19, "Over baseline mean", COLORS[-1]),
                                                  (over_best, .19, "Over strongest baseline", COLORS[2])]:
                ax.bar([i + offset for i in range(len(values))], values, width=.36, label=label, color=color)
            ax.set_xticks(range(3), ENVIRONMENTS)
            ax.set_title(model)
            ax.set_ylabel(unit)
    axes[0, 0].legend(fontsize="small")
    return fig


def plot_costs(plt, folder):
    records = [row for n in (7, 8, 9) for row in read_table(folder, n)]
    lookup = {(r["environment"], r["model"], r["method"]): r for r in records}
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), layout="constrained")
    metrics = [("api_calls", "API calls"), ("tokens", "Tokens"), ("elapsed_seconds", "Time (s)"),
               ("interaction", "Steps or turns")]
    for ax_row, model in zip(axes, MODELS):
        for ax, (metric, label) in zip(ax_row, metrics):
            for j, method in enumerate(METHODS):
                heights = []
                for env in ENVIRONMENTS:
                    rec = lookup[env, model, method]
                    field = metric
                    if metric == "interaction":
                        field = "turns_all_tasks" if env == "InterCodeSQL" else "steps_successful_tasks"
                    heights.append(float(rec[field]))
                ax.bar([i + .16 * (j - 2) for i in range(3)], heights, width=.15, color=COLORS[j], label=method)
            ax.set_xticks(range(3), ("ALF", "Web", "SQL"))
            ax.set_title(f"{model} · {label}")
            if metric == "tokens":
                ax.set_yscale("log")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=5)
    return fig


def plot_detection(plt, folder):
    labels = {"execution_error": "Execution error", "action_repeat": "Action repeat (last 3)",
              "observation_repeat": "Observation repeat (last 3)",
              "history_action_repeat": "Action repeat (history)", "history_state_repeat": "State repeat (history)",
              "CLEAR": "CLEAR"}
    rows = read_table(folder, 14)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True, layout="constrained")
    for ax, prefix, title in zip(axes, ("recall", "false_alarm"), ("Recall", "False alarm rate")):
        rates = [float(r[prefix + "_pct"]) for r in rows]
        lower = [max(0, v - float(r[prefix + "_low"])) for r, v in zip(rows, rates)]
        upper = [max(0, float(r[prefix + "_high"]) - v) for r, v in zip(rows, rates)]
        ax.barh(range(len(rows)), rates, xerr=[lower, upper], capsize=3,
                color=[COLORS[-1] if r["method"] == "CLEAR" else COLORS[2] for r in rows])
        ax.set_yticks(range(len(rows)), [labels[r["method"]] for r in rows])
        ax.set_xlabel(f"{title} (%, Wilson 95% CI)")
    axes[0].invert_yaxis()
    return fig


def plot_ranks(plt, folder):
    ranks, contrasts = read_table(folder, 16), read_table(folder, 17)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.8), layout="constrained")
    left.bar([r["method"] for r in ranks], [float(r["mean_rank"]) for r in ranks],
             color=[COLORS[-1] if r["method"] == "CLEAR" else COLORS[2] for r in ranks])
    left.tick_params(axis="x", rotation=20)
    left.set_ylabel("Mean rank (lower is better)")
    right.set_xscale("log")
    right.axvline(.05, linestyle="--", linewidth=1, color="#656565", label="0.05")
    for index, row in enumerate(contrasts):
        p = float(row["p_holm"])
        right.scatter(p, index, marker="s" if p <= .05 else "o",
                      facecolors=COLORS[-1] if p <= .05 else "none", edgecolors=COLORS[2])
    right.set_yticks(range(len(contrasts)), [f"CLEAR vs {r['baseline']}" for r in contrasts])
    right.invert_yaxis()
    right.set_xlabel("Holm-adjusted p (log scale)")
    right.legend()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", type=int, choices=(3, 4, 5, 6))
    parser.add_argument("--tables", type=Path, required=True, help="Directory with this figure's source CSV tables")
    parser.add_argument("--out", type=Path, required=True, help="Figure filename, e.g. results/figure3.pdf")
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plot = {3: plot_gains, 4: plot_costs, 5: plot_detection, 6: plot_ranks}[args.figure]
    fig = plot(plt, args.tables)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    plt.close(fig)


if __name__ == "__main__":
    main()
