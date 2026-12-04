# CLEAR in ALFWorld

The paper uses ALFWorld for two experiments.

- **Household tasks.** CLEAR plans and executes actions such as opening a cabinet or picking up an object. The agent records task success, steps and model usage for the performance and cost analysis. [Household agent](main/run.py)
- **Component ablation.** The runner varies stall detection, experience adaptation and correction verification on the same household tasks with fixed training inputs. The P and L groups each have their own full configuration. [Controller](ablation/clear_ablation_core.py) · [Experiment runner](ablation/run.py) · [Tasks and training inputs](ablation/inputs/)

## Run the code

Run these commands from the repository root. To check the bundled inputs and exercise the controller on synthetic observations, use Python alone:

```sh
python3 experiments/alfworld/ablation/run.py check
python3 experiments/alfworld/ablation/verify_clear_ablation_core.py
```

For live runs, use a Python 3.12 environment on Linux or WSL. Load your model credentials following the [repository setup](../../README.md), then install the environment and download the games:

```sh
python -m pip install -r experiments/alfworld/requirements.txt
export ALFWORLD_DATA="$PWD/local-data/alfworld"
mkdir -p "$ALFWORLD_DATA"
alfworld-download
```

Run the standalone agent with the model selected in `OPENAI_MODEL`:

```sh
python experiments/alfworld/main/run.py --mode eval --split eval_out_of_distribution \
  --num_envs 1 --recovery-mode lcr --recovery-log-dir runs/alfworld-agent \
  --memory_path experiments/alfworld/ablation/inputs/train_memory.jsonl
```

For the component ablation, the runner uses GPT-5-mini. This command runs one task with the full P controller. Omit `--groups` and `--task-index` to use the full schedule.

```sh
python experiments/alfworld/ablation/run.py run --groups P0 --task-index 1 --output runs/alfworld-ablation
```

The bundled environment configuration comes from ALFWorld. [Upstream project](https://github.com/alfworld/alfworld) · [License notice](assets/ALFWorld-LICENSE.txt)
