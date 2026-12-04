# Experiment analysis

This directory contains the analysis code for the paper’s performance, interaction-cost and cross-environment statistical evaluations.

| Part of the paper | Implementation |
| --- | --- |
| Task performance and cost | Aggregates task-level outcomes by run, environment and model. [Task summaries](summarize_main.py) |
| Cross-environment statistical analysis | Computes ranks from environment-level success rates and applies the paper’s significance tests. [Rank analysis](rank_tests.py) |
| Presentation of experimental results | Draws the performance, cost, implicit-stall and rank plots from aggregate data. [Plotting code](plot_figures.py) |

The [reported aggregates](reported/) contain the values transcribed from the manuscript. The task summarizer takes a complete task-level export as input. For CLEAR’s per-run results, use the outputs described in the [ALFWorld](../experiments/alfworld/README.md), [WebShop](../experiments/webshop/README.md) and [InterCodeSQL](../experiments/sql/README.md) guides.

From the repository root, run the rank analysis on the bundled aggregates using the Python standard library:

```sh
python3 analysis/rank_tests.py --out results/ranks
```
