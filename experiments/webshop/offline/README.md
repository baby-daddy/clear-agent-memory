# CLEAR implicit-stall detection

This directory implements the WebShop implicit-stall analysis in Section 4.6. At a fixed point in a shopping task, CLEAR uses the instruction and visible history to decide whether recent actions produced task-relevant evidence. It checks information about products and selected options against earlier observations so that revisiting a page or repeating a selection does not count as fresh progress.

| Stage of the implicit-stall experiment | Implementation |
| --- | --- |
| Trajectory collection and selection | The [collector](collect_episode.py) runs the shopping agent with recovery and memory writes disabled. [Prefix preparation](prepare_prefixes.py) extracts the visible history up to the selected checkpoint. |
| Semantic stall detection | The [prediction entry](run.py) evaluates the visible prefix using [product evidence and option changes](evidence_protection.py) and [task-state diagnosis](task_state_diagnosis.py). |
| Human reference labels | The [annotation interface](annotation_packets.py) presents the same visible history to each rater. The [rating instructions](annotation_instructions_zh.md) define the labels, and the [agreement script](annotation_agreement.py) combines the returned ratings and adjudications. |

## Run the detector

Run the bundled example from the repository root. It uses the Python standard library and requires no model credentials.

```sh
python3 experiments/webshop/offline/run.py predict \
  --prefixes experiments/webshop/offline/data/example_prefix.jsonl \
  --out results/stall/example.csv
```

To summarize the bundled decisions against the human references, use a fresh output directory.

```sh
python3 experiments/webshop/offline/run.py tables --out results/stall/summary
```

To run the detector on the original shopping histories, supply the private WebShop episode files to [prefix preparation](prepare_prefixes.py) and pass the resulting JSONL to `predict`. To collect a fresh trajectory, use the [online setup](../README.md) and the collector above.
