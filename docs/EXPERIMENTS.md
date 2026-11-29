# Thesis experiments: FP8 + model replication + SM clock locking on H100 PCIe

> **v6** - four precisions in a 2 x 2 design: BF16, FP8-W, **FP8-KV** (new), FP8-W+KV.
> **B0 baseline** (new, run before E1): `python experiments/b0_baseline_opt.py` reproduces
> Recasens et al. (OPT-1.3B FP16) on this setup and adds energy; `analysis/plot_b0.py`.
> Full step-by-step guide with explanations (Arabic): **docs/GUIDE_AR.md** (section 7 lists what
> changed in v6 and whether earlier E1 runs must be repeated).

Code for every test in the experiment plan, with matplotlib figures and LaTeX/CSV tables.

```
thesis_exp/
├── config.py               ALL settings: GPU specs, models, levels, repeats, vLLM flags
├── common.py               servers, replicas, MPS, nginx router, clocks, power cap, measuring
├── power_logger.py         NVML power / energy / clock / temperature every 50 ms
├── experiments/            one script per test (run on the GPU, except E0 and *_bca/*_select)
│   ├── e0_roofline_analytical.py   Phase 0.5  roofline + predicted knee   (laptop, no GPU)
│   ├── p1_download.sh              Phase 1    dataset + all models (run in tmux)
│   ├── p1_setup_check.sh           Phase 1    can I lock clocks / cap power / run MPS?
│   ├── p1_preflight.py             Phase 1    versions + flags + tiny end-to-end runs
│   ├── p1_noise_check.py           Phase 1    5 identical runs -> run-to-run noise
│   ├── e1_batch_sweep.py           Phase 2    E1 throughput plateau
│   ├── e1_bca.py                   Phase 2    Bopt from E1 (no GPU)
│   ├── e2_replication.py           Phase 3    E2 replicas, MPS vs time-slicing
│   ├── e2_select_best.py           Phase 3    best setup per model (no GPU)
│   ├── e3_energy.py                Phase 4    E3 clock locking vs power capping
│   ├── e4_accuracy.py              Phase 5    E4 lm-evaluation-harness
│   ├── e5_latency_load.py          Phase 6    E5 Poisson request rates
│   ├── e6_profile.sh               Phase 7    E6 Nsight Systems + Nsight Compute
│   ├── e6_plan.py                  Phase 7    E6 helper: attention kernel + kernels/step from nsys
│   ├── e6b_decode_energy.py        Phase 7    E6b decode-only energy (differential)
│   └── e6_profile_decode.py                   fixed 220-in / 210-out workload for profiling (config.DECODE_*)
├── analysis/               turns results/ into figures/ and tables/
│   ├── make_all.py         build EVERYTHING that has results (safe to run any time)
│   ├── plot_e1.py … plot_e6.py, make_ablation.py, parse.py, bca.py, style.py
└── tests/make_fake_results.py   synthetic results to dry-run the whole pipeline
```

## 1. Before renting the GPU (on your laptop)

```bash
pip install matplotlib pandas numpy
python experiments/e0_roofline_analytical.py      # Table 14, Figures 9 and 10
```
Check the architecture numbers in `config.py` against each model's `config.json`
(or run with `--from-hub` if you have internet and `huggingface_hub`).

**Dry-run the whole analysis with fake data** (proves every plot script works):
```bash
THESIS_OUT=/tmp/thesis_dry python tests/make_fake_results.py
THESIS_OUT=/tmp/thesis_dry python analysis/make_all.py
# look at /tmp/thesis_dry/figures and /tmp/thesis_dry/tables  (numbers are FAKE)
```

Download the ShareGPT file into `data/`:
`data/ShareGPT_V3_unfiltered_cleaned_split.json` (from the `anon8231489123/ShareGPT_Vicuna_unfiltered` dataset on Hugging Face).

## 2. On the rented H100 PCIe (VM or bare metal with sudo)

First hour on the machine - do these in order, and do not start E1 until step 6 passes:

```bash
# 1. get the code
git clone https://github.com/<you>/<your-thesis-repo>.git thesis_exp && cd thesis_exp
# 2. system tools
sudo apt-get install -y nginx tmux
# 3. Python environment (uv picks the PyTorch build that matches the driver)
pip install uv && uv venv --python 3.12 ~/venv && source ~/venv/bin/activate
uv pip install -r requirements.txt --torch-backend=auto     # vllm version pinned inside!
hf auth login        # or: huggingface-cli login   (Llama-3.1-8B is gated)
# 4. start the big downloads in the background (tmux window 1)
tmux new -s dl   ->  bash experiments/p1_download.sh   ->  Ctrl+b d
# 5. hardware check: clocks, power cap, MPS, sudo  (~5 min)
bash experiments/p1_setup_check.sh
# 6. SOFTWARE PREFLIGHT: versions + every flag + tiny end-to-end runs (~20 min)
python experiments/p1_preflight.py --quick     # 1 min: versions and flags only
python experiments/p1_preflight.py             # full: serve x4 precisions, MPS, clock, lm-eval, ncu
# 7. freeze the exact environment that passed, and save it
uv pip freeze > requirements.lock.txt && git add requirements.lock.txt results/versions.json \
   results/preflight_report.txt && git commit -m "environment that passed preflight" && git push
# 8. noise check, then E1
python experiments/p1_noise_check.py
```

If a preflight line says FAIL, it names what to change - usually a flag name in `config.py`
(`BENCH_EXTRA_FLAGS`, `EXTRA_SERVE_FLAGS`), a metric name in `common.MetricsPoller`, or a
bench.json field in `analysis/parse.py` (`BENCH_MAP`). Fix, re-run `--quick`, then the full check.

Run the experiments **in this order** (each one needs the previous):

| Step | Command | GPU h (approx.) | Produces |
|---|---|---|---|
| E1 | `python experiments/e1_batch_sweep.py --models qwen3-4b` then the rest | 28 | results/e1 |
| BCA | `python experiments/e1_bca.py` | 0 | results/bopt.json |
| E2 | `python experiments/e2_replication.py --models qwen3-4b` then the rest | 30 | results/e2, e2_max_replicas.json |
| best | `python experiments/e2_select_best.py` | 0 | results/best_setup.json |
| E3 | `python experiments/e3_energy.py` | 30 | results/e3 |
| E4 | `python experiments/e4_accuracy.py` | 8 | results/e4 |
| E5 | `python experiments/e5_latency_load.py --best-clock <MHz from Table 8>` | 8 | results/e5 |
| E6 | `bash experiments/e6_profile.sh` | 6 | results/e6 |
| E6b | `python experiments/e6b_decode_energy.py` | 6 | results/e6b |
| all | `python analysis/make_all.py` | 0 | figures/, tables/ |

Tips
* Run long steps inside `tmux` so they survive a dropped connection.
* Every script **resumes**: finished runs are skipped, so just start it again.
* `--dry-run` prints the plan of E1/E2/E3 without touching the GPU.
* Copy `results/` off the machine every day (`rsync -a results/ laptop:...`).
* Do Qwen3-4B through ALL steps first; add the other models if hours remain.

## 3. What goes into the thesis

| Thesis item | File | Script |
|---|---|---|
| Table 5 plateau + Bopt | tables/table5_plateau_bopt | plot_e1 |
| Table 6 replication (main) | tables/table6_replication | plot_e2 |
| Table 7 max replicas | tables/table7_max_replicas | plot_e2 |
| Table 8 clock locking | tables/table8_clock_locking | plot_e3 |
| Table 9 power cap configured vs actual | tables/table9_power_cap | plot_e3 |
| Table 10 accuracy | tables/table10_accuracy | plot_e4 |
| Table 11 hypotheses (review the suggested verdicts!) | tables/table11_hypotheses | make_ablation |
| Table 12 attention-kernel profile | tables/table12_attention_profile | plot_e6 |
| Table 13 ablation (most important) | tables/table13_ablation_<model> | make_ablation |
| Table 14 analytical roofline | tables/table14_roofline_prediction | e0 |
| Table 15 predicted vs measured knee | tables/table15_knee_predicted_vs_measured | plot_e1 |
| Table 16 latency under load | tables/table16_latency_under_load | plot_e5 |
| Fig 1 throughput vs batch | figures/fig1_throughput_vs_batch | plot_e1 |
| Fig 2 throughput vs KV usage | figures/fig2_throughput_vs_kv_usage | plot_e1 |
| Fig 3 Pareto clock vs cap | figures/fig3_pareto_clock_vs_cap | plot_e3 |
| Fig 4 power timeline | figures/fig4_power_timeline | plot_e3 |
| Fig 5 latency vs request rate | figures/fig5_latency_vs_rate | plot_e5 |
| Fig 6 replica overlap timeline | Nsight Systems screenshot | e6_profile.sh |
| Fig 7 measured roofline | figures/fig7_roofline_measured | plot_e6 |
| Fig 8 tok/J waterfall | figures/fig8_waterfall_<model> | make_ablation |
| Fig 9 analytical roofline | figures/fig9_roofline_analytical | e0 |
| Fig 10 predicted throughput | figures/fig10_predicted_throughput | e0 |
| Fig 11 BCA marginal efficiency | figures/fig11_bca_marginal_efficiency | plot_e1 |
| Fig 12 replicas vs throughput and tok/J | figures/fig12_replicas_throughput_energy | plot_e2 |
| Fig 13 accuracy change | figures/fig13_accuracy_change | plot_e4 |

Every table is written as `.csv` (raw numbers) and `.tex` (LaTeX, needs `\usepackage{booktabs}`).
Every figure is written as `.pdf` (for LaTeX) and `.png`.

## 4. Method notes to state in the thesis

* All runs go through the nginx router, even with 1 replica, so router overhead is equal.
* `--ignore-eos`: every request produces its full ShareGPT output length, so BF16 and FP8
  generate exactly the same number of tokens.
* Energy = NVML total-energy counter (end − start) over the benchmark window; trapezoid
  integral of 50 ms power samples as a cross-check (`energy_trapz_J`). GPU board only.
* Dynamic energy subtracts idle power measured in `p1_setup_check.sh`.
* BCA uses the marginal-gain form of Paper 2's Eq. 2 (`--criterion absolute` for the other).
* Best setup = highest throughput whose median ITL meets the **BF16** relaxed SLO.
* Energy-optimal clock = highest tok/J with ≤ 5 % throughput loss (`analysis/plot_e3.py`).
* Profiled runs (E6) use `enforce_eager=True` and are never used for throughput or energy.
