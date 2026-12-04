"""Rebuild Tables 16–17 and the omnibus test from Table 3 using exact ranks."""

import argparse
import csv
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from itertools import permutations, product
from pathlib import Path

from paper_tables import ENVIRONMENTS, METHODS, MODELS, write_table


def read_ranks(path):
    expected = set(product(ENVIRONMENTS, MODELS, METHODS))
    rates = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["environment"], row["model"], row["method"]
            value = Decimal(row["mean"])
            if key not in expected or key in rates or not value.is_finite() or not 0 <= value <= 100:
                raise ValueError(f"Unexpected, duplicate or invalid success rate: {key}")
            rates[key] = value
    if missing := expected - rates.keys():
        raise ValueError(f"Missing Table 3 cells: {sorted(missing)}")
    ranks = []
    for env in ENVIRONMENTS:
        scores = [sum(rates[env, model, method] for model in MODELS) / 2 for method in METHODS]
        if len(set(scores)) != len(scores):
            raise ValueError(f"Tied scores in {env}; this exact null assumes untied ranks.")
        ranks.append([1 + sum(other > score for other in scores) for score in scores])
    return ranks


def exact_null(ranks):
    n, k = len(ranks), len(METHODS)
    rank_sums = tuple(map(sum, zip(*ranks)))
    observed_ss = sum(r * r for r in rank_sums)
    orders = tuple(permutations(range(1, k + 1)))

    # The omnibus statistic is invariant to relabeling methods. Holding the
    # first block fixed represents k! equally likely assignments per outcome.
    fixed = orders[0]
    omnibus_tail = 0
    for second, third in product(orders, repeat=2):
        sums = (a + b + c for a, b, c in zip(fixed, second, third))
        omnibus_tail += sum(r * r for r in sums) >= observed_ss
    p = Fraction(omnibus_tail, len(orders) ** (n - 1))

    # A named pair requires the *unconditional* null. Convolve its signed
    # rank difference over the three independently permuted blocks.
    one_block = Counter(order[0] - order[1] for order in orders)
    distribution = Counter({0: 1})
    for _ in range(n):
        combined = Counter()
        for previous, count in distribution.items():
            for delta, multiplicity in one_block.items():
                combined[previous + delta] += count * multiplicity
        distribution = combined
    total = sum(distribution.values())
    clear = METHODS.index("CLEAR")
    contrasts = []
    for index, method in enumerate(METHODS):
        if index != clear:
            difference = rank_sums[index] - rank_sums[clear]
            tail = sum(count for x, count in distribution.items() if abs(x) >= abs(difference))
            contrasts.append((Fraction(tail, total), method, Fraction(difference, n)))
    contrasts.sort()
    adjusted = Fraction(0)
    posthoc = []
    for index, (raw, baseline, gap) in enumerate(contrasts):
        adjusted = max(adjusted, min(Fraction(1), (len(contrasts) - index) * raw))
        posthoc.append((baseline, float(gap), float(raw), float(adjusted), adjusted <= Fraction(1, 20)))
    q = Fraction(12 * observed_ss, n * k * (k + 1)) - 3 * n * (k + 1)
    w = q / (n * (k - 1))
    return rank_sums, posthoc, (float(q), float(p), float(w), str(p), total)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table3", type=Path,
                        default=Path(__file__).resolve().parent / "reported" / "table3.csv")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ranks = read_ranks(args.table3)
    sums, contrasts, omnibus = exact_null(ranks)
    order = sorted(range(len(METHODS)), key=sums.__getitem__)
    per_method = [(METHODS[i], *(row[i] for row in ranks), sums[i] / len(ranks)) for i in order]
    args.out.mkdir(parents=True, exist_ok=True)
    write_table(args.out / "table16.csv", ("method", *ENVIRONMENTS, "mean_rank"), per_method)
    write_table(args.out / "table17.csv", ("baseline", "mean_rank_gap", "p_two_sided", "p_holm",
                                           "significant_at_0.05"), contrasts)
    write_table(args.out / "friedman.csv", ("Q", "p", "Kendall_W", "p_fraction", "assignments"), [omnibus])
    print(f"Friedman Q={omnibus[0]:.4f}, p={omnibus[1]:.8f}, Kendall W={omnibus[2]:.4f}")


if __name__ == "__main__":
    main()
