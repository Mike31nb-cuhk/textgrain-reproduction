"""Collect every number quoted in the report from the raw experiment records.

Reads the per-response JSONL files of the Qwen3.5-9B runs and writes
report/figures/numbers.json. Nothing is typed in by hand.

    .venv/bin/python -I report/scripts/collect_numbers.py
"""
import json
import math
from collections import defaultdict
from pathlib import Path

from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output"
ALPHA = 0.01


def records(path):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [100 * (mid - half), 100 * (mid + half)]


def mcnemar_exact(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * float(binom.cdf(min(b, c), n, 0.5)))


def summarise(path, cuts, per_condition_cut=None):
    """cuts: {'0': {family: threshold}, '64': {...}}; score > cut is a detection."""
    groups = defaultdict(list)
    for r in records(path):
        groups[r["condition"]["id"]].append(r)
    out = {}
    for cid, rs in groups.items():
        fam = rs[0]["condition"]["family"]
        row = dict(n=len(rs), family=fam, value=rs[0]["condition"].get("value"),
                   columns=rs[0]["condition"].get("columns"))
        row["mean_token_kl"] = sum(
            sum(d["token_kl"] for d in r["diagnostics"]) / len(r["diagnostics"]) for r in rs) / len(rs)
        row["mean_entropy"] = sum(
            sum(d["base_entropy"] for d in r["diagnostics"]) / len(r["diagnostics"]) for r in rs) / len(rs)
        row["transform_ms"] = 1000 * sum(
            sum(d["transform_seconds"] for d in r["diagnostics"]) / len(r["diagnostics"]) for r in rs) / len(rs)
        row["generation_ms"] = 1000 * sum(r["seconds"] / len(r["tokens"]) for r in rs) / len(rs)
        for n in ("0", "64"):
            cut = (per_condition_cut or {}).get(cid, cuts)[n][fam]
            dets = [r["detection"][n][fam] for r in rs]
            row[f"cal_hits_{n}"] = sum(d["score"] > cut for d in dets)
            row[f"theory_hits_{n}"] = sum(d["p_value"] < ALPHA for d in dets)
            row[f"mean_scored_{n}"] = sum(d["n_scored"] for d in dets) / len(dets)
            row[f"threshold_{n}"] = cut
        row["ci"] = wilson(row["cal_hits_0"], row["n"])
        row["flags"] = {r["id"]: r["detection"]["0"][fam]["score"] > (per_condition_cut or {}).get(cid, cuts)["0"][fam]
                        for r in rs}
        # solver diagnostics where available
        ds = [d for r in rs for d in r["diagnostics"] if "requested_beta" in d or "achieved_beta" in d]
        if ds:
            row["budget_positions"] = len(ds)
            if "dual_gap" in ds[0]:
                row["max_dual_gap"] = max(d["dual_gap"] for d in ds)
                row["over_budget"] = sum(d["mean_column_kl"] > d["requested_beta"] * d["token_entropy"] + 1e-9 for d in ds)
                row["lp_feasible"] = sum(d["solver_status"] == "LP feasible" for d in ds)
                used = sum(d["mean_column_kl"] for d in ds)
                allowed = sum(d["requested_beta"] * d["token_entropy"] for d in ds)
                row["budget_utilisation"] = used / allowed if allowed else None
            else:  # Algorithm A.1 records
                row["not_converged"] = sum(d.get("converged") is False for d in ds)
                row["over_budget"] = sum(d["achieved_beta"] > d["requested_beta"] + 1e-5 for d in ds)
                row["max_excess_nats"] = max(
                    (d["achieved_beta"] - d["requested_beta"]) * d["token_entropy"] for d in ds)
        out[cid] = row
    return out, groups


def main():
    cuts = json.loads((OUT / "qwen35_main_v3/thresholds.json").read_text())["values"]
    numbers = {}

    main_rows, main_groups = summarise(OUT / "qwen35_main_v3/test.jsonl", cuts)
    numbers["main_v3"] = main_rows
    # false positives on the unwatermarked test responses, each family's own detector
    control = main_groups["control"]
    numbers["generated_negatives"] = {
        fam: {n: dict(n=len(control),
                      cal_fp=sum(r["detection"][n][fam]["score"] > cuts[n][fam] for r in control),
                      theory_fp=sum(r["detection"][n][fam]["p_value"] < ALPHA for r in control))
              for n in ("0", "64")}
        for fam in ("textgrain", "kgw", "mcmark", "gumbel")}

    budget_rows, _ = summarise(OUT / "qwen35_budget_ot/test.jsonl", cuts)
    numbers["budget_ot"] = budget_rows

    reward_rows, _ = summarise(OUT / "qwen35_reward_ablation/test.jsonl", cuts)
    numbers["uniform_reward"] = reward_rows
    paired = {}
    for cid, row in reward_rows.items():
        beta = row["value"]
        g = budget_rows[f"budget_ot_{beta:g}"]
        gumbel_only = sum(g["flags"][k] and not row["flags"][k] for k in row["flags"])
        uniform_only = sum(row["flags"][k] and not g["flags"][k] for k in row["flags"])
        paired[f"{beta:g}"] = dict(gumbel_hits=g["cal_hits_0"], uniform_hits=row["cal_hits_0"],
                                   gumbel_kl=g["mean_token_kl"], uniform_kl=row["mean_token_kl"],
                                   gumbel_only=gumbel_only, uniform_only=uniform_only,
                                   mcnemar_p=mcnemar_exact(gumbel_only, uniform_only))
    numbers["reward_paired"] = paired

    col_cuts_raw = json.loads((OUT / "qwen35_column_ablation/thresholds.json").read_text())
    numbers["column_thresholds_raw_keys"] = list(col_cuts_raw.keys())
    per_cond = {}
    values = col_cuts_raw.get("by_condition") or col_cuts_raw.get("values") or col_cuts_raw
    for cid, v in values.items():
        if isinstance(v, dict) and "0" in v:
            per_cond[cid] = {n: (v[n] if isinstance(v[n], dict) else {"textgrain": v[n]}) for n in ("0", "64")}
    col_rows, _ = summarise(OUT / "qwen35_column_ablation/test.jsonl", cuts, per_cond)
    numbers["columns"] = col_rows
    numbers["column_cut_source"] = {k: v["0"] for k, v in per_cond.items()}

    for block in ("main_v3", "budget_ot", "uniform_reward", "columns"):
        for row in numbers[block].values():
            row.pop("flags", None)
    (ROOT / "report/figures/numbers.json").write_text(json.dumps(numbers, indent=1))

    def show(title, rows, keys):
        print(f"\n== {title}")
        for cid, r in rows.items():
            print(f"{cid:24s}", " ".join(f"{k}={r.get(k):.4g}" if isinstance(r.get(k), float) else f"{k}={r.get(k)}" for k in keys))

    base = ["n", "mean_token_kl", "cal_hits_0", "theory_hits_0", "cal_hits_64", "theory_hits_64", "mean_scored_0", "transform_ms", "generation_ms"]
    show("main_v3 (A.1 solver, baselines)", main_rows, base + ["mean_entropy", "not_converged", "over_budget", "max_excess_nats", "budget_positions"])
    show("budget_ot (certified sweep)", budget_rows, base + ["over_budget", "max_dual_gap", "lp_feasible", "budget_positions", "budget_utilisation"])
    show("uniform reward", reward_rows, base + ["over_budget", "max_dual_gap"])
    show("columns", col_rows, base + ["threshold_0", "over_budget", "max_dual_gap"])
    print("\n== reward paired", json.dumps(paired, indent=1))
    print("\n== generated negatives", json.dumps(numbers["generated_negatives"], indent=1))
    print("\ncolumn thresholds file keys:", numbers["column_thresholds_raw_keys"], numbers["column_cut_source"])


if __name__ == "__main__":
    main()
