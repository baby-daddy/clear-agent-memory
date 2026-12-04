"""Column names and design of the CLEAR main experiments (Tables 3–9)."""

import csv

ENVIRONMENTS = ("ALFWorld", "WebShop", "InterCodeSQL")
MODELS = ("Qwen3-max", "GPT-5-mini")
METHODS = ("ReAct", "Try Again", "Reflexion", "ADaPT", "CLEAR")
TASK_COUNTS = dict(zip(ENVIRONMENTS, (134, 300, 200)))
TASK_TYPES = ("Pick", "Clean", "Heat", "Cool", "Look", "Pick2")
MEAN_FIELDS = ("environment", "model", "method", "mean", "sd")


def write_table(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)
