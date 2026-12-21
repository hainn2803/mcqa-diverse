#!/usr/bin/env python3
"""Report conditional base and external replay over the 27 three-object MCQA configs.

Counts describe coverage. Accuracy weights O1/O2/O3 equally within each config,
then weights configs equally. An empty denominator makes the score undefined.
"""
import argparse
import csv
from itertools import product
from pathlib import Path
from statistics import fmean, pstdev

from eval_mcqa_3objects_replay import CONFIGS, DIMS, METHODS, MODES, PATHS

METRICS = ("B-Replay", "E-Replay")
GROUPS = {"O": ("O1", "O2", "O3"), "Q": ("Q",), "AP": ("AP",)}
EXPECTED = set(product(CONFIGS, MODES, PATHS, METRICS))


def read_run(root, dim, method, seed):
    path = root / f"dim{dim}" / method / f"seed{seed}" / "per_config.csv"
    rows, support = {}, {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        for line, r in enumerate(csv.DictReader(f), 2):
            try:
                cfg, mode, var = r["config"], r["regime"], r["intervention"]
                key = cfg, mode, (var, r["mediator"]), r["metric"]
                if (r["dim"], r["method"], r["seed"]) != (str(dim), method, str(seed)):
                    raise ValueError("wrong dimension, method or seed")
                if key not in EXPECTED or key in rows:
                    raise ValueError(f"unexpected or duplicate row {key}")
                total, n, correct = (int(r[k]) for k in ("n_total", "n_eligible", "correct"))
                if not (total > 0 and 0 <= correct <= n <= total):
                    raise ValueError("invalid replay counts")
                den = "all" if mode == "invariance" else "successful_change"
                if r["denominator"] != den or (den == "all" and n != total):
                    raise ValueError("incorrect replay denominator")
                if support.setdefault((cfg, mode, var), (total, n)) != (total, n):
                    raise ValueError("inconsistent support across replay paths")
                rows[key] = (total, n, 100 * correct / n if n else None)
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{line}: {exc}") from exc
    if missing := EXPECTED.difference(rows):
        raise ValueError(f"{path}: {len(missing)} missing rows, e.g. {min(missing)}")
    return rows


def summarize(root, dim, methods, seed):
    runs = {m: read_run(root, dim, m, seed) for m in methods}
    for key in EXPECTED:
        if len({run[key][0] for run in runs.values()}) != 1:
            raise ValueError(f"dim{dim}: methods have different test bank sizes for {key}")
    summary, details = [], []
    for mode, var in product(MODES, GROUPS):
        anchors = GROUPS[var]
        for src, dst in PATHS:
            if src != anchors[0]:
                continue
            for metric in METRICS:
                info = dict(dim=dim, seed=seed, regime=mode, intervention=var, metric=f"{metric}_{dst}",
                            denominator="all" if mode == "invariance" else "successful_change")
                row = dict(info)
                for method, run in runs.items():
                    scores = []
                    total = eligible = 0
                    for cfg in CONFIGS:
                        ns, counts, xs = zip(*(run[cfg, mode, (a, dst), metric] for a in anchors))
                        total += sum(ns)
                        eligible += sum(counts)
                        acc = None if None in xs else fmean(xs)
                        if acc is not None:
                            scores.append(acc)
                        details.append(dict(info, method=method, config=cfg, n_total=sum(ns),
                                            n_eligible=sum(counts), accuracy_pct=acc))
                    complete = len(scores) == len(CONFIGS)
                    row[method + "_n_configs"] = len(scores)
                    row[method + "_n_total"] = total
                    row[method + "_n_eligible"] = eligible
                    row[method + "_mean_pct"] = fmean(scores) if complete else None
                    row[method + "_sd_pp"] = pstdev(scores) if complete else None
                summary.append(row)
    return summary, details


def save(path, records):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results_mcqa_3objects_replay"))
    p.add_argument("--dim", type=int, choices=DIMS, nargs="+", default=DIMS)
    p.add_argument("--method", choices=METHODS, nargs="+", default=METHODS)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if len(set(args.method)) != len(args.method):
        p.error("each method must be specified only once")
    dest = args.root / "report" / f"seed{args.seed}"
    try:
        reports = {d: summarize(args.root, d, args.method, args.seed) for d in args.dim}
        dest.mkdir(parents=True, exist_ok=True)
        for dim, (summary, details) in reports.items():
            save(dest / f"dim{dim}.csv", summary)
            save(dest / f"dim{dim}_per_config.csv", details)
            print(f"\ndim{dim}  seed={args.seed}  mean ± SD (%)  [defined configs]  eligible/total")
            print(f"{'Regime':<12} {'Var':<4} {'Metric':<13}" + "".join(f"{m:>37}" for m in args.method))
            for r in summary:
                line = f"{r['regime']:<12} {r['intervention']:<4} {r['metric']:<13}"
                for m in args.method:
                    avg, sd = r[m + "_mean_pct"], r[m + "_sd_pp"]
                    score = "--" if avg is None else f"{avg:.2f} ± {sd:.2f}"
                    support = f"{r[m + '_n_eligible']}/{r[m + '_n_total']}"
                    line += f"{score:>16} [{r[m + '_n_configs']:2d}] {support:>14}"
                print(line)
        print(f"\nSaved reports in {dest}")
    except (OSError, ValueError, csv.Error) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
