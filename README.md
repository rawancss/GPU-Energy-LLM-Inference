# Reducing GPU Power Consumption in Memory-Bound LLM Inference through Targeted Data Movement Optimization

Code, measurement tools and analysis scripts for the master's thesis of **Rawan Alharthi**
(Computer Engineering, King Khalid University; supervisor: Prof. Mohamed Saleh Attri).

<!-- After the first Zenodo release, paste the DOI badge here, e.g.
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX) -->

**Interactive demo:** [bytes read per decode step, BF16 vs FP8](https://rawancss.github.io/GPU-Energy-LLM-Inference/)

---

## Overview

During the decode phase of large language model (LLM) inference, every generated token
requires reading all model weights and each request's KV cache from GPU memory, while doing
little arithmetic with them. Decode is therefore **memory-bound**, and much of the GPU's
energy goes into moving data rather than computing.

This repository measures how much GPU energy is saved by **moving fewer bytes per token** on an
NVIDIA H100 PCIe, using four levers:

| Lever | What it changes |
|---|---|
| L1 · FP8 weights | Halves the weight bytes read per decode step |
| L2 · FP8 KV cache | Halves the KV-cache bytes read per token |
| L3 · Right-sized batch + model replicas | Shares each weight read across requests; uses the memory left free |
| L4 · SM clock locking (vs power capping) | Lowers the compute clock while the GPU waits for memory |

Energy is measured with NVML every 50 ms and reported as **joules per token**, together with
throughput, latency (TTFT, ITL) and accuracy. Memory traffic is measured with Nsight Compute
to link **bytes removed** to **joules saved**.

## Experiments

| ID | Question | Script | Main outputs |
|---|---|---|---|
| E0 | Analytical roofline and predicted knee (no GPU) | `experiments/e0_roofline_analytical.py` | Fig. 9–10, Table 14 |
| P1 | Setup, preflight and run-to-run noise | `experiments/p1_*.{sh,py}` | `results/preflight_report.txt` |
| B0 | Baseline: reproduce Recasens et al. (OPT-1.3B, FP16) and add energy | `experiments/b0_baseline_opt.py` | Fig. B0, Tables B0-1/B0-2 |
| E1 | Precision (BF16, FP8-W, FP8-KV, FP8-W+KV) × batch size 1–512 | `experiments/e1_batch_sweep.py`, `e1_bca.py` | Fig. 1, 14, 15; Tables 5, 15, 17, 18 |
| E2 | Model replicas at the advisor's batch (MPS vs time-slicing) | `experiments/e2_replication.py` | Tables 6–7, Fig. 12 |
| E3 | SM clock locking vs power capping | `experiments/e3_energy.py` | Fig. 3–4, Tables 8–9 |
| E4 | Accuracy of each precision (GSM8K, MMLU, WikiText) | `experiments/e4_accuracy.py` | Table 10, Fig. 13 |
| E5 | Latency under Poisson load | `experiments/e5_latency_load.py` | Fig. 5, Table 16 |
| E6 | DRAM bytes per token (Nsight Compute) | `experiments/e6_profile.sh` | Tables 12, 19; Fig. 7 |
| E6b | Decode-only energy per token (differential) → joules per byte removed | `experiments/e6b_decode_energy.py` | Tables 20, 21; Fig. 16 |

## Requirements

- **GPU:** NVIDIA H100 PCIe 80 GB (other Hopper GPUs work; results will differ)
- **Permissions:** `sudo` for clock locking and power capping (E3), MPS (E2), Nsight Compute counters (E6)
- **Software:** Python 3.12, vLLM 0.32.0 (CUDA 12.9), lm-evaluation-harness, Nsight Systems and Nsight Compute.
  The exact environment used in the thesis is pinned in `requirements.lock.txt`.
- **Data:** ShareGPT (`ShareGPT_V3_unfiltered_cleaned_split.json`), downloaded by `experiments/p1_download.sh`

## Quick start

**Without a GPU** (checks the whole analysis pipeline on synthetic data):

```bash
pip install matplotlib pandas numpy
python experiments/e0_roofline_analytical.py
THESIS_OUT=/tmp/dry python tests/make_fake_results.py
THESIS_OUT=/tmp/dry python analysis/make_all.py
```

**On the H100:**

```bash
uv venv --python 3.12 ~/venv && source ~/venv/bin/activate
uv pip install -r requirements.lock.txt
bash experiments/p1_download.sh
bash experiments/p1_setup_check.sh
python experiments/p1_preflight.py
python experiments/p1_noise_check.py
python experiments/b0_baseline_opt.py
python experiments/e1_batch_sweep.py --models qwen3-4b
python experiments/e1_bca.py
# ... E2 to E6, see docs/EXPERIMENTS.md
python analysis/make_all.py
```

Full instructions: [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) (English) and
[`docs/GUIDE_AR.md`](docs/GUIDE_AR.md) (Arabic, with an explanation of every script).

## Repository structure

```
config.py            all settings: GPU, models, precisions, batch sizes, clocks, repeats
common.py            start vLLM servers, run one measured benchmark, clocks, replicas
power_logger.py      NVML power/clock/temperature sampler (50 ms)
experiments/         one script per experiment (P1, B0, E0-E6b)
analysis/            parsing, figures and tables (make_all.py builds everything)
tests/               synthetic results for a dry run without a GPU
docs/                guides and the interactive demo page (GitHub Pages)
results/             raw runs: results/<experiment>/<run>/ (bench.json, power.csv, metrics.csv, meta.json)
figures/, tables/    outputs of the analysis
```

## Measurement method (summary)

- One factor is changed at a time; the same 2,000 ShareGPT prompts (seed 0) and fixed output lengths (`--ignore-eos`) are used in every run.
- Prefix caching is disabled so that warm-up and repeated runs do the same work.
- GPU power is sampled with NVML every 50 ms; energy is integrated (trapezoidal rule) over the window in which requests are being served and cross-checked with the GPU's hardware energy counter.
- Results are medians of 3–5 repeats with the interquartile range.
- Energy is GPU energy only; host CPU and DRAM energy are not included.

## Results

Raw results, figures and tables for the thesis are in `results/`, `figures/` and `tables/`
<!-- or: are archived with the release on Zenodo (DOI above) -->.

## How to cite

If you use this code, please cite the thesis and this repository:

```bibtex
@mastersthesis{alharthi2026thesis,
  author = {Alharthi, Rawan},
  title  = {Reducing GPU Power Consumption in Memory-Bound LLM Inference through Targeted Data Movement Optimization},
  school = {King Khalid University},
  year   = {2026},
  type   = {Master's thesis}
}

@software{alharthi2026code,
  author  = {Alharthi, Rawan},
  title   = {Code for: Reducing GPU Power Consumption in Memory-Bound LLM Inference},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/rawancss/GPU-Energy-LLM-Inference}
}
```

GitHub also shows a **"Cite this repository"** button generated from [`CITATION.cff`](CITATION.cff).

## License

Released under the MIT License (see [`LICENSE`](LICENSE)).

## Acknowledgements

Supervised by Prof. Mohamed Saleh Attri, Department of Computer Engineering, King Khalid University.
The experimental design builds on Recasens et al., *Mind the Memory Gap* (IEEE CLOUD 2025), and
Ma et al., *The Illusion of Power Capping in LLM Decode* (PPAM 2026).
