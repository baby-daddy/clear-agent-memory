# CLEAR

**Semantic Progress-Aware and Verifiable Closed-Loop Recovery for Long-Horizon Agents**

CLEAR helps an agent recover when its actions stop advancing the task. It uses environment feedback to identify the obstacle, adapts a successful experience to the current state, then checks whether the correction was executed and helped the task progress.

## Experiments in the paper

| Experiment | What the code does | Guide |
| --- | --- | --- |
| ALFWorld household tasks | Runs CLEAR on household instructions and records task completion and interaction cost. | [ALFWorld](experiments/alfworld/README.md) |
| WebShop shopping tasks | Runs CLEAR as it searches for products, selects options and makes a purchase under the task constraints. | [WebShop](experiments/webshop/README.md) |
| InterCodeSQL query tasks | Runs CLEAR on interactive database tasks, using execution feedback to revise a query before submission. | [InterCodeSQL](experiments/sql/README.md) |
| CLEAR component ablation | Varies progress detection, experience adaptation and correction verification on a fixed set of ALFWorld tasks. | [Ablation runner](experiments/alfworld/ablation/run.py) |
| WebShop implicit-stall detection | Evaluates CLEAR’s stall diagnoses on fixed shopping histories against human judgments. | [Implicit-stall experiment](experiments/webshop/offline/README.md) |
| Cross-environment analysis | Summarizes task performance and resource costs and computes success-rate ranks across environments. | [Analysis guide](analysis/README.md) |

## Run locally

From the repository root, these examples use Python’s standard library and run without model credentials:

```sh
python3 experiments/alfworld/ablation/verify_clear_ablation_core.py
python3 experiments/webshop/offline/run.py predict \
  --prefixes experiments/webshop/offline/data/example_prefix.jsonl \
  --out results/webshop-example.csv
```

For a live run, copy [.env.example](.env.example) to `.env` and set `OPENAI_API_KEY` there. Set `OPENAI_MODEL` and `OPENAI_BASE_URL` for your provider when needed. The online shopping agent also needs `WEBSHOP_URL`. Load the file in the shell that will start the experiment, then follow the environment guide for installation and data setup.

```sh
set -a
. ./.env
set +a
```
