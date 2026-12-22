# textGrain on Qwen3.5-9B: an independent reproduction

Course project for ESTR2018 Probability for Engineers (CUHK), by Feifan Yang and Qiwan Li.

textGrain is a watermark for language-model text described in an OpenAI technical
report (October 2026). This repository holds our own implementation of its generator
and detector, the experiments we ran on Qwen3.5-9B, and the project report.
It is not affiliated with OpenAI. OpenAI released a
[reference implementation](https://github.com/openai/textgrain) in December 2026;
our code was written before it and has not been compared against it.

**Report:** [`report/ESTR2018_Report_YangFeifan_LiQiwan.pdf`](report/ESTR2018_Report_YangFeifan_LiQiwan.pdf)

![Detection against distortion](report/figures/fig_tradeoff.png)

## Results

100 WaterBench test prompts per row, 128 generated tokens per response, one key,
thresholds calibrated for a 1% false-positive rate.

| Watermark | Mean token KL (nats) | Detected (of 100) |
|---|---|---|
| textGrain, β = 0.05 | 0.047 | 32 |
| textGrain, β = 0.1 | 0.098 | 71 |
| textGrain, β = 0.2 | 0.199 | 89 |
| textGrain, β = 0.4 | 0.389 | 97 |
| textGrain, β = 1 | 0.655 | 97 |
| KGW, δ = 1.49 | 0.101 | 75 |
| MCMark, 16 channels | 0.384 | 97 |
| Gumbel-max | 0.945 | 100 |

Replacing the Gumbel reward with a uniform one lowers detection by 7 to 17 responses
for β ≤ 0.4. The study is small (one model, one key, two tasks); see the report for
intervals and limitations.

## Layout

| Path | Content |
|---|---|
| `textgrain/` | Core method: keyed blocks and rewards, the report's Algorithm A.1, the Gamma detector, a Gumbel-max baseline |
| `experiments_qwen/` | Qwen3.5-9B harness: model wrapper, KGW and MCMark transforms, data splits, calibration, evaluation |
| `sweeps/` | The dual solver with a budget certificate (`budgeted_ot.py`), and the budget, reward and column sweeps |
| `output/` | Summary tables of every run (CSV and JSON) |
| `report/` | LaTeX source, figure and table scripts, and the PDF |
| `tests/`, `experiments_qwen/tests/` | Unit tests |

## Running

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests experiments_qwen/tests
```

The tests need no GPU. Three of them compare our MCMark transform with the authors'
code and are skipped unless the files listed in `experiments_qwen/vendor/SOURCES.json`
are placed in that folder.

The experiments need a GPU and the Qwen3.5-9B checkpoint (about 20 GB); ours ran on
one RTX 5090 D and used about 18 GB of its memory. These are the commands we ran:

```bash
python -m experiments_qwen.run prepare  --out output/qwen35_main_v3   # WaterBench files and splits
python -m experiments_qwen.run download --out output/qwen35_main_v3   # checkpoint, pinned revision
python -m experiments_qwen.run develop  --out output/qwen35_main_v3   # strength matching on development prompts
python -m experiments_qwen.run generate --out output/qwen35_main_v3   # Algorithm A.1 sweep and other watermarks
python -m experiments_qwen.run evaluate --out output/qwen35_main_v3
python sweeps/qwen_budget_ot.py          # budget sweep with the dual solver (main results)
python sweeps/qwen_reward_ablation.py    # Gumbel against uniform reward
python sweeps/qwen_column_ablation.py    # 16 to 128 columns
python sweeps/plot_textgrain_overlay.py  # collects output/qwen35_comparison/plot_data.csv
```

The sweeps reuse the prompts, calibration texts and thresholds of the main run, so
that run comes first. We have not repeated the full pipeline from a fresh clone.

To rebuild the report from the summaries:

```bash
python report/scripts/make_tables.py
python report/scripts/make_fig_tradeoff.py
cd report && tectonic -X compile main.tex
```

## Not included

- The per-response records with per-token diagnostics (about 350 MB) and the saved
  development distributions. `report/scripts/collect_numbers.py` reads these records;
  its output is kept in `report/figures/numbers.json`.
- Model weights and the WaterBench files, which `prepare` and `download` fetch.
- The MCMark source files, because the upstream repository has no license.

## Third-party material

- The method is from the textGrain technical report (OpenAI, 2026).
- `experiments_qwen/vendor/kgw.py` is from [MarkLLM](https://github.com/THU-BPM/MarkLLM)
  (Apache-2.0, license in the same folder) and is used only by a parity test.
- Prompts and reference answers come from [WaterBench](https://github.com/THU-KEG/WaterBench) (MIT).
- The MCMark transform follows [the authors' code](https://github.com/RayRuiboChen/MCMark).

## License

Our code and report are released under the MIT License (see `LICENSE`).
`experiments_qwen/vendor/kgw.py` keeps its Apache-2.0 license, and
`report/neurips_2026.sty` is the NeurIPS 2026 style file.

## AI assistance

We used LLMs and coding agents to help write the experiment code and to refine the report.
