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

For live evaluation, start a WebShop server with its catalog and search index. Set the model credentials and `WEBSHOP_URL` as described in the [repository setup](../../README.md). Use a bank of successful training episodes with the [full CLEAR runner](online/run_cohort.py), and supply the three fixed demonstrations as a JSON array of strings. The runner accepts explicit request and token budgets and exports task outcomes and usage. To build the bank from your own training episodes, use the [memory builder](online/build_success_memory.py). [WebShop installation](https://github.com/princeton-nlp/WebShop)

The shopping interaction format and fixed demonstration are adapted from ReAct. [Original implementation](https://github.com/ysymyth/ReAct) · [License notice](online/LICENSE-ReAct.txt)
