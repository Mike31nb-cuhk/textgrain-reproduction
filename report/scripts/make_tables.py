"""Write the LaTeX table bodies of the report from the experiment outputs.

Inputs: report/figures/numbers.json (from collect_numbers.py) and the summary
files under output/. Outputs: report/tables/*.tex, pulled in with \\input.

    .venv/bin/python -I report/scripts/make_tables.py
"""
import csv
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output"
TAB = ROOT / "report/tables"
TAB.mkdir(exist_ok=True)

num = json.loads((ROOT / "report/figures/numbers.json").read_text())
plot = {r["condition"]: r for r in csv.DictReader(open(OUT / "qwen35_comparison/plot_data.csv", newline=""))}
matched = json.loads((OUT / "qwen35_main_v3/matched.json").read_text())
theory_cols = {(int(r["columns"]), r["length"]): r for r in csv.DictReader(
    open(OUT / "qwen35_column_ablation/theoretical_threshold_comparison.csv", newline=""))}
col_summary = {(int(r["columns"]), r["domain"], r["length"]): r for r in csv.DictReader(
    open(OUT / "qwen35_column_ablation/summary_with_timing.csv", newline=""))}


def pct(x):
    return f"{round(100 * float(x))}"


# ---- Table 1: Gumbel vs. uniform reward ---------------------------------------
lines = []
for beta in ("0.1", "0.2", "0.4", "0.6", "0.8", "1"):
    r = num["reward_paired"][beta]
    g, u = r["gumbel_hits"], r["uniform_hits"]
    gs = f"\\textbf{{{g}}}" if r["mcnemar_p"] < 0.05 else f"{g}"
    lines.append(f"{float(beta):.1f} & {r['gumbel_kl']:.3f} & {r['uniform_kl']:.3f} & {gs} & {u} & "
                 f"{Decimal(repr(r['mcnemar_p'])).quantize(Decimal('0.01'), ROUND_HALF_UP)} \\\\")
(TAB / "tab_reward.tex").write_text("\n".join(lines) + "\n")

# ---- Table 2 (appendix): budget sweep, two solvers, two decision rules ----------
betas = ["0.01", "0.025", "0.05", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.65", "0.7", "0.8", "0.85", "0.9", "1"]
lines = []
for b in betas:
    a1 = plot[f"tg_{b}"]
    dual = num["budget_ot"][f"budget_ot_{b}"]
    assert abs(float(plot[f"budget_ot_{b}"]["mean_token_kl"]) - dual["mean_token_kl"]) < 1e-9
    assert round(100 * float(plot[f"budget_ot_{b}"]["detection_rate"])) == dual["cal_hits_0"]
    uni = num["uniform_reward"].get(f"uniform_reward_{b}")
    uni_txt = f"{uni['cal_hits_0']} & {uni['theory_hits_0']}" if uni else "-- & --"
    lines.append(f"{b} & {float(a1['mean_token_kl']):.3f} & {pct(a1['detection_rate'])} & "
                 f"{dual['mean_token_kl']:.3f} & {dual['cal_hits_0']} & {dual['theory_hits_0']} & "
                 f"{100 * dual['budget_utilisation']:.1f} & {uni_txt} \\\\")
(TAB / "tab_sweep.tex").write_text("\n".join(lines) + "\n")

# ---- Table 3 (appendix): calibrated vs. theoretical rule, with realised FPR ------
cuts = json.loads((OUT / "qwen35_main_v3/thresholds.json").read_text())["values"]["0"]
neg = num["generated_negatives"]
rows = []


def base(label, cid, family):
    r = num["main_v3"][cid]
    p = plot[cid]
    rows.append((label, r["mean_token_kl"], cuts[family], r["cal_hits_0"], r["theory_hits_0"],
                 f"{pct(p['generated_fpr'])}/{pct(p['reference_fpr'])}",
                 f"{neg[family]['0']['theory_fp']}"))
    assert neg[family]["0"]["cal_fp"] == round(100 * float(p["generated_fpr"]))


for b in ("0.05", "0.1", "0.2"):
    base(f"KGW, $\\delta={matched[f'kgw_{b}']:.2f}$", f"kgw_{b}", "kgw")
base("MCMark, 16 channels", "mcmark", "mcmark")
base("Gumbel-max", "gumbel", "gumbel")
rows.append(None)
for m in (16, 32, 64, 128):
    s = col_summary[(m, "all", "0")]
    t = theory_cols[(m, "0")]
    assert int(s["theoretical_hits"]) == int(t["hits"])
    rows.append((f"textGrain, $\\beta=0.2$, $m={m}$", float(s["mean_token_kl"]), float(s["threshold"]),
                 int(s["hits"]), int(t["hits"]),
                 f"{pct(s['generated_fpr'])}/{pct(s['reference_fpr'])}", f"{pct(t['generated_fpr'])}"))
lines = []
for r in rows:
    if r is None:
        lines.append("\\midrule")
        continue
    label, kl, cut, cal, theory, fpr_cal, fpr_theory = r
    lines.append(f"{label} & {kl:.3f} & {cut:.2f} & {cal} & {theory} & {fpr_cal} & {fpr_theory} \\\\")
(TAB / "tab_rules.tex").write_text("\n".join(lines) + "\n")

for name in ("tab_reward", "tab_sweep", "tab_rules"):
    print(f"== {name}")
    print((TAB / f"{name}.tex").read_text())
