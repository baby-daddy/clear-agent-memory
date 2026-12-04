# CLEAR on WebShop

The paper uses WebShop in two experiments.

- **Online shopping performance and cost.** CLEAR searches for products, selects options and completes purchases. The evaluation records task success, reward and the resources used per task. [Shopping agent](online/react_webshop_eval_runner.py) · [Evaluation runner](online/run_cohort.py)
- **Offline implicit-stall detection.** CLEAR classifies recent interactions in recorded shopping sessions. The experiment compares its decisions with human judgments of whether the task was progressing. [Offline experiment and commands](offline/README.md)

## Run CLEAR

From the repository root, install the client dependency and run a shopping task with a scripted model and a simulated shop.

```sh
python3 -m pip install -r experiments/webshop/online/requirements.txt
python3 experiments/webshop/online/react_webshop_eval_runner.py --demo --out-dir results/webshop-demo
```

For live evaluation, start a WebShop server with its catalog and search index. Load the model credentials and `WEBSHOP_URL` using the [repository setup](../../README.md). Put successful training episodes in `local-data/webshop/train-episodes/` as `fixed_*.json` files from the online runner with `split=train`. Save the three fixed demonstrations as a JSON array of strings in `local-data/webshop/demonstrations.json`. [WebShop installation](https://github.com/princeton-nlp/WebShop)

Build the training memory, then run the fixed shopping cohort. The example budgets apply per task. Choose a new output directory for each run.

```sh
python3 experiments/webshop/online/build_success_memory.py \
  --train-dir local-data/webshop/train-episodes --out local-data/webshop/train-memory.json
python3 experiments/webshop/online/run_cohort.py --mode full \
  --train-memory local-data/webshop/train-memory.json --demonstrations local-data/webshop/demonstrations.json \
  --max-calls 80 --token-budget 100000 --max-completion-tokens 1800 --out results/webshop-live
```

The run writes per-task outcomes to `tasks.csv` and aggregate performance and usage to `summary.json` in the output directory.

The shopping interaction format and fixed demonstration are adapted from ReAct. [Original implementation](https://github.com/ysymyth/ReAct) · [License notice](online/LICENSE-ReAct.txt)
