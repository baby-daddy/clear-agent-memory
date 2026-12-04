# CLEAR on InterCodeSQL

In the paper’s interactive SQL experiment, CLEAR inspects a Spider database, executes a candidate query and uses the returned rows or error message to revise its answer. It retrieves successful queries at the start of a task and when execution stalls. [SQL agent](clear.py) · [Experience memory](sql_memory.py)

For the performance and cost analysis, the runner records task success, query reward, model usage, elapsed time and interaction turns. [Evaluation runner](run.py) · [Result aggregation](results.py)

## Prepare the environment

From the repository root, enter the SQL directory. Run the remaining commands there with Python 3.10 or newer and SQLite support.

```sh
cd experiments/sql
python -m pip install -r requirements.txt
mkdir -p data
curl -fL https://raw.githubusercontent.com/princeton-nlp/intercode/master/data/sql/spider/ic_spider_dev.json -o data/ic_spider_dev.json
curl -fL https://raw.githubusercontent.com/princeton-nlp/intercode/master/data/sql/spider/ic_spider_dbs.sql -o data/ic_spider_dbs.sql
python prepare.py --dataset data/ic_spider_dev.json --dump data/ic_spider_dbs.sql --output databases
```

The preparation script verifies both downloads and builds the SQLite databases. For dataset attribution and terms, see [InterCode Spider](https://github.com/princeton-nlp/intercode/tree/master/data/sql/spider), [Spider](https://yale-lily.github.io/spider) and the [InterCode software notice](INTERCODE-LICENSE.md).

## Run CLEAR

Set `OPENAI_API_KEY` and `OPENAI_MODEL` in your shell. Set `OPENAI_BASE_URL` if your provider uses a custom endpoint. Supply three fixed training demonstrations as a JSON array of strings in `data/clear-three.json`. Each demonstration should show the `inspect[SQL]`, `answer[SQL]` and `submit` protocol.

Supply a JSONL memory bank of successful training episodes. To build one from CLEAR training episode files in `data/train-episodes/`, run:

```sh
python -m tools.import_success_memory --episodes data/train-episodes --memory memories/train.jsonl
```

Start a run in a new output directory:

```sh
python run.py --method clear --protocol paper-settings \
  --dataset data/ic_spider_dev.json --databases databases \
  --demonstrations data/clear-three.json --memory memories/train.jsonl \
  --output runs/clear-01
```

Each run starts from its own copy of the training memory and can reuse successful submissions on later tasks. The output directory contains the run configuration, episode records, a per-task CSV and a run summary.
