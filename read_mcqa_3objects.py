#!/usr/bin/env python3
"""Read three-object MCQA results, with one comparison table per dimension.

Run next to results_mcqa_3objects_independent/. No model or third-party packages
are required. Every configuration has equal weight. Means and SDs are percentages.
The unqualified Restore uses all pairs. Restore|IIA uses __direct_correct, which
does not require that the answer changed. E-Replay uses recipient_different.
"""
import argparse
import csv
import json
import math
import os
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

METHODS = ("SDAS", "GDAS-R", "GDAS-O")
REGIMES = ("controlled", "sensitive", "invariance")
VARS = ("O1", "O2", "O3", "Q", "AP", "AT")
DESC = {v: VARS[max(3, i + 1):] for i, v in enumerate(VARS)}
SKIP = {"cache", "trained_handles", "readouts", "logs", "checkpoints", "report"}
CODES = {"SDAS": "SDAS", "GDAS_02-0002-000002": "GDAS-R",
         "GDAS_02-0202-020202": "GDAS-R-all",
         "GDAS_22-0022-000022": "GDAS-O", "GDAS_22-2222-222222": "GDAS-F"}


def warn(message):
    print(f"[warning] {message}", file=sys.stderr)


def short(v):
    return v.removesuffix("_swap")


def metric_map(v, restore):
    """Exact keys only. A full-chain Joint differs from all partial joints."""
    names = {"direct_iia": "IIA", "joint": "Joint"}
    for raw in (v, v + "_swap") if v.startswith("O") else (v,):
        names[f"Y_after_{raw}"] = "IIA"
        chain = "_".join((raw, *DESC[v], "Y"))
        names[f"Joint_{chain}_after_{raw}"] = "Joint"
    for d in DESC[v]:
        names[f"Y_via_{d}_replay"] = f"B-Replay_{d}"
        names[f"Y_after_{d}_replay_recipient_different"] = f"E-Replay_{d}"
        if restore in ("all", "both"):
            names[f"Y_restored_via_{d}"] = f"Restore_{d}"
        if restore in ("direct_correct", "both"):
            names[f"Y_restored_via_{d}__direct_correct"] = f"Restore|IIA_{d}"
    return names


def sources(base, method):
    """Prefer config exports over summaries and avoid counting cache or bank copies."""
    exports, summaries, banks = [], [], []
    for folder, dirs, files in os.walk(base):
        p = Path(folder)
        dirs[:] = sorted(d for d in dirs if d.lower() not in SKIP
                         and not d.startswith(".") and CODES.get(d, method) == method)
        if "summary.csv" in files:
            summaries.append(p / "summary.csv")
        if "metrics.json" in files and p.name in REGIMES and short(p.parent.name) in VARS:
            banks.append(p / "metrics.json")
            continue
        if "metrics.csv" in files:
            exports.append(p / "metrics.csv")
        elif "metrics.json" in files and p.name not in REGIMES:
            exports.append(p / "metrics.json")
        else:
            continue
        # Per-variable, per-bank files below a grid export repeat the same data.
        if any(short(d) in VARS for d in dirs):
            dirs[:] = [d for d in dirs if short(d) not in VARS]
    return exports, summaries, banks


def bank_file(path):
    return path.name == "metrics.json" and path.parent.name in REGIMES and short(path.parents[1].name) in VARS


def read_rows(path):
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = csv.DictReader(f)
            if {"intervention", "dataset", "metric"} <= set(rows.fieldnames or []):
                yield from rows
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return
    if bank_file(path):
        data = {path.parents[1].name: {path.parent.name: data}}
    for var, banks in data.items():
        if short(var) not in VARS or not isinstance(banks, dict):
            continue
        for regime, metrics in banks.items():
            if regime not in REGIMES:
                continue
            for name, score in metrics.items():
                record = score if isinstance(score, dict) else {"value": score}
                yield dict(record, intervention=var, dataset=regime, metric=name)


def score(row):
    n = row.get("n")
    n = int(n) if n not in (None, "") else None
    if n == 0:
        return None
    if n is not None and n < 0:
        raise ValueError(f"negative sample count {n}")
    if n and row.get("correct") not in ("", None):
        value = int(row["correct"]) / n
    elif row.get("value") not in (None, ""):
        value = float(row["value"])
    else:
        raise ValueError("expected a value or correct/n")
    if not 0 <= value <= 1:
        raise ValueError(f"invalid accuracy {value}, expected a fraction in [0,1]")
    return value * 100, n


def config_id(row, metadata, path):
    config = metadata.get("config")
    layers = {short(k): v for k, v in config.items()} if isinstance(config, dict) else {}
    layers.update({short(k): val for k, val in row.items()
                   if k and short(k) in VARS and val not in (None, "")})
    if all(v in layers for v in VARS):
        return "_".join(f"{v}L{int(layers[v])}" for v in VARS)
    tag = row.get("config")
    if not tag and path.name == "summary.csv":
        raise ValueError("summary has no configuration identifiers")
    folder = path.parents[2] if bank_file(path) else path.parent
    return (tag or folder.name).replace("_swapL", "L")


def load_method(base, method, dim, names):
    # Key by the actual layer tuple, never by file order.
    results = {}
    for paths in sources(base, method):
        for path in paths:
            try:
                settings = (path.parents[2] if bank_file(path) else path.parent) / "settings.json"
                meta = json.loads(settings.read_text()) if settings.exists() else {}
                if meta.get("dim") is not None and int(meta["dim"]) != dim:
                    warn(f"skipping {path} (settings dim={meta['dim']}, expected {dim})")
                    continue
                seeds = re.findall(r"(?:^|[/_-])seed[_-]?(\d+)(?=[/_-]|$)", str(path.relative_to(base)))
                default_seed = meta.get("seed", seeds[-1] if seeds else "")
                for row in read_rows(path):
                    v = short(row.get("intervention") or "")
                    regime = (row.get("dataset") or "").lower()
                    metric = names.get(v, {}).get(row.get("metric"))
                    if not metric or regime not in REGIMES:
                        continue
                    measurement = score(row)
                    if measurement is None:
                        continue
                    seed = str(row.get("seed", default_seed))
                    cfg = config_id(row, meta, path)
                    key = (seed, cfg, regime, v, metric)
                    if key in results and not math.isclose(results[key][0], measurement[0], abs_tol=1e-7):
                        raise ValueError(f"conflicting scores for {key}, check duplicate runs")
                    results[key] = measurement
            except (OSError, ValueError, TypeError, csv.Error) as exc:
                raise ValueError(f"{path}: {exc}") from exc
        if results:
            if paths and bank_file(paths[0]):
                warn(f"{base}: using individual bank files, some runs may be incomplete")
            break  # summaries duplicate the individual exports
    return results


def stats(values, ddof):
    if not values:
        return None, None
    data = [s[0] for s in values.values()]
    sd = None if len(data) <= ddof else (statistics.stdev if ddof else statistics.pstdev)(data)
    return statistics.mean(data), sd


def number(x):
    return "" if x is None else round(x, 6)


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def report(args, dim):
    folder = args.root / f"dim{dim}"
    names = {v: metric_map(v, args.restore) for v in args.variable}
    by_seed = defaultdict(lambda: defaultdict(dict))
    for method in args.method:
        base = folder / method
        values = load_method(base, method, dim, names)
        if not values:
            warn(f"no evaluation rows in {base}")
        for (seed, cfg, regime, v, label), item in values.items():
            if regime in args.regime:
                by_seed[seed][method, regime, v, label][cfg] = item
    if not by_seed:
        return False
    summary, details = [], []
    for seed, groups in sorted(by_seed.items()):
        configs = {m: set() for m in args.method}
        for (method, _, _, _), entries in groups.items():
            configs[method].update(entries)
        common = set.intersection(*configs.values())
        counts = "  ".join(f"{m}={len(c)}" for m, c in configs.items())
        print(f"\ndim{dim}  seed={seed or '?'}  configs: {counts}  common={len(common)}")
        if any(c != common for c in configs.values()):
            warn(f"dim{dim}: different config sets. Deltas require identical sets. "
                 "Use --common to restrict to shared configs.")
        if args.common and not common:
            warn(f"dim{dim}: no shared configs for this seed")
            continue
        for regime in args.regime:
            print(f"\n{regime.upper()}    mean ± SD (%)    [n] = incomplete config coverage")
            print(f"{'Var':<4} {'Metric':<16}" + "".join(f"{m:>19}" for m in args.method)
                  + "".join(f"{'Δ'+m[-1]+' (pp)':>10}" for m in args.method if m != "SDAS" and "SDAS" in args.method))
            for v in args.variable:
                for label in dict.fromkeys(names[v].values()):
                    record = dict(dim=dim, seed=seed, regime=regime, intervention=v, metric=label)
                    line = f"{v:<4} {label:<16}"
                    members, means = {}, {}
                    if args.common:
                        shared = common.intersection(*(groups.get((m, regime, v, label), {})
                                                       for m in args.method))
                    for method in args.method:
                        entries = groups.get((method, regime, v, label), {})
                        target = common if args.common else configs[method]
                        if args.common:
                            entries = {cfg: val for cfg, val in entries.items() if cfg in shared}
                        members[method] = set(entries)
                        avg, sd = stats(entries, args.ddof)
                        means[method] = avg
                        cell = "--" if avg is None else f"{avg:.2f} ± " + ("n/a" if sd is None else f"{sd:.2f}")
                        if entries and len(entries) != len(target):
                            cell += f"[{len(entries)}]"
                        line += f"{cell:>19}"
                        record[method + "_n_configs"] = len(entries)
                        record[method + "_mean_pct"] = number(avg)
                        record[method + "_sd_pp"] = number(sd)
                        for cfg, (value, n) in sorted(entries.items()):
                            details.append(dict(dim=dim, seed=seed, config=cfg, method=method,
                                                regime=regime, intervention=v, metric=label,
                                                accuracy_pct=number(value), n_examples=n))
                    for method in args.method:
                        if method == "SDAS" or "SDAS" not in means:
                            continue
                        delta = None
                        if members[method] and members[method] == members["SDAS"]:
                            delta = means[method] - means["SDAS"]
                        record["delta_" + method[-1] + "_pp"] = number(delta)
                        line += f"{'--':>10}" if delta is None else f"{delta:>+10.2f}"
                    print(line)
                    summary.append(record)
    if not details:
        return False
    if not args.no_csv:
        dest = args.out or args.root / "report"
        write_csv(dest / f"dim{dim}.csv", summary)
        write_csv(dest / f"dim{dim}_per_config.csv", details)
        print(f"\nSaved {dest / f'dim{dim}.csv'} and {dest / f'dim{dim}_per_config.csv'}")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results_mcqa_3objects_independent"))
    p.add_argument("--dim", "--dims", type=int, nargs="+", help="default: all dimN folders")
    p.add_argument("--method", choices=METHODS, nargs="+", default=METHODS)
    p.add_argument("--variable", "--var", choices=VARS, nargs="+", default=VARS)
    p.add_argument("--regime", choices=REGIMES, nargs="+", default=REGIMES)
    p.add_argument("--restore", choices=("all", "direct_correct", "both"), default="all")
    p.add_argument("--ddof", type=int, choices=(0, 1), default=0, help="0 population SD, 1 sample SD")
    p.add_argument("--common", action="store_true", help="use only configs shared by all requested methods")
    p.add_argument("--out", type=Path, help="default: ROOT/report")
    p.add_argument("--no-csv", action="store_true", help="print only")
    args = p.parse_args()
    dims = args.dim or sorted(int(x.name[3:]) for x in args.root.glob("dim*")
                              if x.is_dir() and x.name[3:].isdigit())
    if not dims:
        p.error(f"no dimN folders under {args.root}. Pass --root with the results directory.")
    success = False
    for dim in dims:
        try:
            success |= report(args, dim)
        except (OSError, ValueError) as exc:
            p.error(str(exc))
    if not success:
        p.error("no matching evaluation data. Check --root and the selected dimensions/methods.")


if __name__ == "__main__":
    main()
