# Experiment Guide: Running the Thesis Experiments in Order, with the Code Explained

> **Version v10** (latest). Compared with v6: a new experiment **E6b**, the **hardware energy
> counter** is now the main energy value, the Nsight Compute settings are corrected, weight
> sizes count the BF16 `lm_head`, and there is a **first-hour checklist**. Every change is
> listed in Section 7 (items 1 to 31).

---

## 0. The big picture

The code has four layers; each one depends on the one before it:

```
config.py            <- 1) settings: every number and option in one place
common.py            <- 2) shared tools: start vLLM, measure, clocks, replicas
power_logger.py         records GPU power and energy every 50 ms
experiments/*.py     <- 3) experiments: one file each, raw results go to results/
analysis/*.py        <- 4) analysis: turns results/ into figures/ and tables/
```

**Experiment chain.** Each step needs the output of the one before it:

```
E0 (theory) -> P1 (setup + checks) -> B0 (baseline: OPT-1.3B) -> E1 -> B_opt -> E2 -> best setup -> E3 -> E5
                                                                  └──> E4 (accuracy)     E6 (bytes) + E6b (decode joules)
```

**Golden rule:** to change a setting, change it in `config.py` only. Do not edit the
experiment files.

---

## 1. Before renting the GPU (on your laptop, no GPU needed)

### 1.1 The analytical model (E0)
```bash
pip install matplotlib pandas numpy
python experiments/e0_roofline_analytical.py
```
**What it does:** for every model and precision it computes how many bytes each token reads,
draws the roofline, and predicts the batch size at which throughput stops growing.
**Outputs:** `figures/fig9_roofline_analytical`, `figures/fig10_predicted_throughput`,
`tables/table14_roofline_prediction`.
**Why it matters:** it is the theoretical evidence that decode is memory-bound (attention at
about 4 FLOP/byte in BF16 against a ridge point of 378). It is later compared with the
measured E1 results (Table 15).

### 1.2 Dry run of the whole analysis on synthetic data
```bash
THESIS_OUT=/tmp/thesis_dry python tests/make_fake_results.py
THESIS_OUT=/tmp/thesis_dry python analysis/make_all.py
```
**What it does:** writes **synthetic** results with the same structure as the real ones and
runs the whole analysis on them. If it finishes without errors, the analysis code is ready
before you pay for a single GPU hour.
⚠️ The numbers are fake. Never use them in the thesis, and never run `make_fake_results.py`
on the rented GPU (it writes into the same `results/` folder).

### 1.3 The ShareGPT file
`experiments/p1_download.sh` downloads it automatically to
`data/ShareGPT_V3_unfiltered_cleaned_split.json` (step 4 below). You only need to download it
yourself if you want it on your laptop. It must not be pushed to GitHub (`.gitignore`
excludes `data/`).

---

## 2. First hours on the H100 PCIe (phase P1)

**Do not start E1 until every line of step 6 is PASS.**

```bash
# 1. the code
git clone https://github.com/rawancss/GPU-Energy-LLM-Inference.git thesis_exp && cd thesis_exp
# 2. system tools
sudo apt-get install -y nginx tmux
# 3. Python environment
pip install uv && uv venv --python 3.12 ~/venv && source ~/venv/bin/activate
uv pip install -r requirements.txt --torch-backend=auto
hf auth login                     # Llama-3.1-8B needs an accepted licence and a login
# 4. large downloads in the background (about 70 GB)
tmux new -s dl   ->   bash experiments/p1_download.sh   ->   Ctrl+b d
# 5. hardware check (about 5 minutes)
bash experiments/p1_setup_check.sh
# 6. software check (about 20 minutes)
python experiments/p1_preflight.py --quick
python experiments/p1_preflight.py
# 7. freeze the environment that worked
uv pip freeze > requirements.lock.txt
# 8. noise check (about 30 minutes)
python experiments/p1_noise_check.py
```

### Step 5: `p1_setup_check.sh` - does the machine allow what you need?
It tests everything the experiments need and prints PASS or FAIL:
- **GPU type:** is it really a PCIe card, with MIG disabled?
- **Permissions:** passwordless `sudo`? Can the SM clock be locked (`-lgc`)? Can the power
  limit be set (`-pl`)?
- **MPS:** does it start? (needed for E2)
- **Software:** are vllm, nginx, nsys, ncu and lm_eval installed?
- **Idle power:** about 2 minutes. The first 10 s are dropped (the GPU is still leaving a busy
  power state); the rest is split into twelve 10 s windows, each window gives its mean power,
  and the **median** of the window means is reported, so a short spike moves one window, not
  the result. Saved in `results/idle_power.json` with the min/max window, standard deviation
  and CV. It is used for the dynamic energy (energy above idle).
  - If it prints **WARNING** (another process on the GPU, or CV above 5 %): stop everything
    else and measure again with `python -c "import common; common.measure_idle_power()"`.

**It also saves the information for the Chapter 3 tables:**

| File | Contains | Fills |
|---|---|---|
| `results/gpu_info.txt` | GPU details | Table 3-1 |
| `results/supported_clocks.txt` | supported SM clocks | Table 3-1 |
| `results/power_limits.txt` | min / max / default power limit | Table 3-1 |
| `results/env.txt` | software versions | Table 3-2 |

⚠️ **If it says "SM clock lock NOT allowed":** E3 is impossible on this machine. Change
provider before going further.

### Step 6: `p1_preflight.py` - do all the commands work together?
It uses a small model (Qwen3-0.6B) to be fast, but runs **the same code** as the experiments:
- every flag exists in your vLLM version, including `--kv-cache-dtype`,
  `--no-enable-prefix-caching` and `--max-num-batched-tokens`;
- `vllm serve` starts with **every precision**, FP8-KV included;
- `vllm bench`, nginx, MPS with two replicas, clock locking, lm-eval and ncu all work.

**Output:** `results/preflight_report.txt`. Every line must be PASS.

### Step 8: `p1_noise_check.py` - how much do repeated runs vary?
It runs the same configuration 5 times (BF16, batch 256, **2,000 prompts**, as in an E1 run)
and prints the **CV** (coefficient of variation) of throughput and energy. Runs 1-3 share one
vLLM server; the server is then **restarted** and runs 4-5 use the new one, because E1 starts
a fresh server for every configuration, so the noise must include that source too. It also
prints the median mJ/token of each server: the two should be within about 2-3 %.
- **CV below 3 %:** good. Write the value in Table 3-6. Any difference between two
  configurations smaller than this is not a real effect.
- **CV above 3 %:** something interferes, e.g. another program, temperature, or a GPU shared
  with other users. Find the cause before E1.

### First-hour checklist (before the large experiments)
1. **`p1_setup_check.sh`:** the minimum power limit must allow **200 W**
   (`results/power_limits.txt`); look at the supported clocks (`results/supported_clocks.txt`).
2. **Start FP8-W once** (`python experiments/p1_preflight.py --quick`) and search
   `logs/*.log` for **"Model loading took X GiB"**: it should be about **4.1 GiB**
   (= 4.39 GB). Also find the line **"Using ... backend"** and note it for the thesis.
3. **Open `power.csv` of the first run:** the `clk_reasons` column must contain numbers (not
   -1) and `power_inst_W` should not be empty. If it is empty the driver does not support the
   field; that is acceptable, because the counter is the main energy value.
4. **E6 on a single cell** (one precision x one batch size):
   `PRECS=bf16 BATCHES=64 bash experiments/e6_profile.sh`. Check that
   `results/e6/plan_qwen3-4b_bf16_b64.json` names a sensible kernel (e.g. `flash_fwd...` or
   `BatchDecode...`) with about 36 x 13 ≈ 470 kernels per step, that
   `results/e6/backend_*.json` names the backend, that no "replay passes" or
   "kernels do not repeat" warning appeared, and that **Measured / analytic** in Table 19 is
   close to 1 (`python analysis/plot_e6.py`). E6 does not skip finished cells, so afterwards
   run only the remaining ones, e.g. `PRECS="fp8w fp8kv fp8wkv" bash experiments/e6_profile.sh`
   and `PRECS=bf16 BATCHES="1 256" bash experiments/e6_profile.sh`.
5. **`p1_noise_check.py`:** write the CV in Table 3-6 **before** E1; it is the ruler for
   every comparison.

---

## 3. The experiments, in order

> **Every experiment resumes where it stopped** (except E6, see above). If the machine
> disconnects, run the same command again and finished runs are skipped.
> Run every experiment inside `tmux` so it survives a closed terminal.
> Every script has `--dry-run`, which prints the plan without using the GPU.

### B0: the baseline - reproduce Recasens et al. and add energy (first experiment)
```bash
python experiments/b0_baseline_opt.py --dry-run      # print the plan and the command
python experiments/b0_baseline_opt.py                # run (resumable)
python analysis/plot_b0.py                           # tables and figure
```
**Idea:** before anything new, repeat **the experiment of the base paper** on your GPU:
- **same setup:** OPT-1.3B, FP16, `--max-model-len 2048`, ShareGPT, one replica, batch 1 to
  512, 3 repeats;
- **new:** every run **also measures energy**, which the paper did not do.

**Outputs:**

| Output | Contains | Used in |
|---|---|---|
| Table B0-1 | per batch: throughput, % of max, KV-cache usage, ITL, mean power, mJ/token, tok/J | 3.7 + 4.1 |
| Table B0-2 | **comparison with the paper:** B_opt, % of max at B_opt, KV usage at B_opt (paper: 96, 83.13 %, 16.32 %) | 3.7 (validation) |
| Figure B0 | (a) throughput curve with the paper's point, (b) **energy per token on the same curve** | 3.7 + 4.1 |

**How to read it:**
- **Validation succeeds** if the curve has **the same shape**: throughput stops growing near
  batch 96 and most of the KV cache stays empty. Absolute numbers **need not match** (their GPU
  was an H100 64 GB). Their 2024 vLLM ran without chunked prefill by default, while vLLM V1
  always uses it; part of any difference can come from this.
- **The addition:** panel (b) shows what that plateau costs in energy. This is the first new
  result of the thesis and links the base paper to your work.

**Why it is "the baseline":** everything after it (Qwen3, FP8, replicas, clocks) uses the same
way of running and measuring that you validated here.

### E1: batch size x precision -> answers RQ1
```bash
python experiments/e1_batch_sweep.py --models qwen3-4b --dry-run   # plan only
python experiments/e1_batch_sweep.py --models qwen3-4b             # main model first
python experiments/e1_batch_sweep.py                               # the other models
```
**What it does:** for each of the four precisions (BF16, FP8-W, FP8-KV, FP8-W+KV) and each
batch size from 1 to 512:
1. starts a vLLM server with `--max-num-seqs B`;
2. sends ShareGPT requests and measures throughput, latency and energy;
3. repeats 3 times.

For Qwen3-4B this is 4 x 12 = 48 configurations x 3 repeats.
**Number of prompts:** small batches are slow, so a run uses
`min(2000, max(100, 10 x B))` prompts (`PROMPTS_PER_BATCH` in config.py), always the
**first** n prompts of the same seeded sample (seed 0).
⚠️ **Effective batch:** the last wave of requests drains one by one, so near the end of a run
fewer than B requests are running. At batch 512 the 2,000 prompts form only about four waves,
so the effect is large. Table 18 therefore has an **Effective batch** column (mean number of
running requests in the measured window); report it next to the nominal batch in Chapter 4.

```python
# experiments/e1_batch_sweep.py: the core of the experiment
with common.serving(m, p, replicas=1, max_num_seqs=b, ...) as ports:   # start the server
    for r in todo:                                                     # missing repeats only
        common.measure(C.RESULTS / EXP / rid, {...meta...}, m, ports,
                       num_prompts=prompts_for(b))                     # measure
```

### E1b: compute B_opt (no GPU)
```bash
python experiments/e1_bca.py          # writes results/bopt.json
```
Applies Equation 2 of Recasens et al. to the E1 results. Details in Section 4.6.

### E2: replicas -> answers RQ2
```bash
python experiments/e2_replication.py --models qwen3-4b --dry-run   # prints R_max per precision
python experiments/e2_replication.py --models qwen3-4b
python experiments/e2_select_best.py  # writes results/best_setup.json
```
**What it does**, for each precision:
1. one replica at batch 512 (the reference);
2. one replica at B_opt;
3. 2, 3, ... replicas at B_opt up to **R_max**, once with MPS and once with time-slicing.

**Precisions:** by default **BF16 and FP8-W+KV** only (`E2_PRECISIONS` in config.py): the
reference and the precision expected to be best in E1. If E1 shows otherwise, change the list.

**R_max (upper bound on the number of replicas):**
```
R_max = floor( 0.90 x 80 GB / (weights + 1.5 GB process overhead + B_opt x KV per request) )
KV per request = KV per token x (220 + 210)
```
Example, Qwen3-4B at B_opt = 192: a BF16 replica needs about 21.7 GB, so **R_max = 3**; an
FP8-W+KV replica needs about 12.0 GB (its embedding/lm_head stay BF16), so **R_max = 6**.
Why not simply "until a replica no longer starts"? Because vLLM can **start** without enough
KV memory for B_opt requests; it then queues requests and the real batch is smaller than B_opt
without any error. `--ignore-rmax` ignores the bound.

Each replica gets `0.90 / R` of the GPU memory, and nginx distributes requests round-robin.

**`e2_select_best.py`:** picks the **best setup**: the highest throughput whose ITL stays within
the relaxed SLO of BF16, i.e. the same speed promise to the user whatever the precision.

### E3: SM clock locking vs power capping -> answers RQ3
```bash
python experiments/e3_energy.py --models qwen3-4b
```
**What it does**, on two setups:
- **baseline:** BF16, one replica, batch 512;
- **best:** from `best_setup.json`.

On each:
- **clock sweep:** default, 1590, 1185, 780, 390 MHz, at 350 W;
- **power-cap sweep:** 300, 250, 200 W, at the default clock.

Each clock is snapped to the nearest supported value (`snap_clock`), and the GPU is reset to
its defaults after every point.

```python
# common.py
def lock_sm_clock(mhz):
    f = snap_clock(mhz)                                   # nearest supported clock
    sh(["nvidia-smi", "-i", "0", "-lgc", f"{f},{f}"], sudo=True)
```
**Afterwards** check in Table 8 that the **applied clock** (`sm_clock_MHz`, from power.csv)
equals the requested one, and in Table 9 the **share of samples limited by the power cap or by
temperature** (from `clk_reasons`): this is what shows whether the cap really acts on the
passively cooled PCIe card.

### E4: accuracy -> answers RQ4
```bash
python experiments/e4_accuracy.py --models qwen3-4b --limit 200    # quick test
python experiments/e4_accuracy.py --models qwen3-4b                # full
```
Runs lm-evaluation-harness with the same precision options: GSM8K, MMLU (5-shot) and WikiText
(perplexity), for the four precisions. Options come from `C.ENGINE_ARGS`, so they are **the
same** as in the energy runs. Greedy decoding, so one repeat is enough.

### E5: latency under load -> answers RQ4
```bash
python experiments/e5_latency_load.py --models qwen3-4b --best-clock 1185
```
Requests arrive as a Poisson process at 1, 2, 4, 8, 16 requests/s and unlimited. Compares the
baseline with the best setup at the best clock from E3.
`--best-clock`: take it from `results/e3_optimal_clock.json`.

### E6: profiling -> explains why, and counts the bytes
```bash
bash experiments/e6_profile.sh      # default lengths 220 in / 210 out = config.DECODE_IN_LEN/OUT_LEN
```
For each precision x batch (1, 64, 256) there are these stages:

| Stage | Tool | Output | Used in |
|---|---|---|---|
| 1 | nsys | timeline + kernel names and times (`kern_*.csv`), attention kernel and kernels per step (`plan_*.json`), backend (`backend_*.json`) | chooses what ncu profiles |
| 2 | ncu on the attention kernel | bytes, time, % of DRAM bandwidth (one replay pass) | Table 12, Figure 7 |
| 2b | ncu on the attention kernel | cache hit rates, stalls, SM use (`ncudetail_*.csv`) | Table 12 |
| 3 | ncu on **all** kernels of about 8 decode steps | **bytes per token** | Table 19 (and Table 20 with E6b) |

**The attention kernel is chosen automatically:** after the nsys stage,
`experiments/e6_plan.py` reads the kernel summary, picks the attention kernel and excludes
the KV-write and block-copy kernels (`reshape_and_cache`, `concat_and_cache`, `copy_blocks`,
`swap_blocks`, `rotary`; e.g. `reshape_and_cache_flash` has "flash" in its name). It also
computes **how many kernels make one step**, so that the ncu window covers whole steps. Both are
printed and saved in `results/e6/plan_*.json`. **Check them after the first run.** You can force
a name with `ATTN_REGEX=regex:kernel_name`.

**ncu settings** (stated in thesis Section 3.5.2):
- `--clock-control none`: keeps the default clocks, as in the energy runs (ncu's own default
  locks the clock to base);
- `--cache-control none`: **does not flush L2** before each kernel. A flush would count data
  that serving reads from L2 as DRAM traffic and inflate the bytes;
- without flushing, the **bytes** must come from **one replay pass**, so the attention
  measurement is split: stage 2 collects bytes and time only (one pass), stage 2b collects
  cache hits and stalls in a separate run (several passes are fine there, because no bytes are
  taken from it). The script prints a **WARNING** if a byte run needed more than one pass.

**In the analysis:** the ncu window starts and ends in the middle of a step, so `plot_e6.py`
**trims it to whole steps** using the attention kernel (once per layer per step), so that
`lm_head` and other once-per-step kernels are counted exactly once per step.
⚠️ **Never use profiling runs for energy or throughput.** They run in eager mode without CUDA
graphs and are slower.

### E6b: decode-only energy (by difference) -> completes E6 and gives Table 20
```bash
python experiments/e6b_decode_energy.py --dry-run
python experiments/e6b_decode_energy.py               # Qwen3-4B, 4 precisions, B = 1, 64, 256, 3 repeats
python analysis/plot_e6b.py
```
**Why:** E1 measures **serving** energy (prefill + decode, with chunked prefill always on in
vLLM V1), while E6 counts **decode-only** bytes. One cannot be divided by the other. E6b
measures decode-only joules on **exactly the E6 cells**.

**How:** the same B requests of 220 input tokens each, all submitted together:
```
full : 210 output tokens per request
one  : 1 output token per request          (= prefill + first token)
E_decode    = E(full) - E(one)             <- prefill cancels out
J/token_dec = E_decode / (B x 209)
```
Energy is read from the **hardware counter** right before and after each episode. Episodes
alternate (full, one, full, ...) until the full episodes add up to at least **30 s**. Mean
decode context 220 + 105 = **325** tokens, as in E0 and E6.

**Outputs:** `results/e6b/<run>/result.json` with decode J/token, ms/token, mean power, the
prefill share of an episode, the applied clock, the power-cap/thermal shares and the
attention backend; the worker output is kept in `logs/e6b_*.log`. **Table 21**, **Figure 16**,
and **Table 20 now uses E6b** instead of E1.
**Time:** about 45 minutes.
**Optional:** `--clocks default 1185 780` repeats the measurement with SM clock locking, to see
whether the link between bytes and joules changes.

### Any time: the analysis
```bash
python analysis/make_all.py
```
Builds every figure and table from the results that exist and skips unfinished experiments.

---

## 4. The important parts of the code

### 4.1 `config.py`: the four precisions
```python
PRECISIONS = {
    "bf16":   {"flags": ["--dtype", "bfloat16"],                         "w_bytes": 2, "kv_bytes": 2},
    "fp8w":   {"flags": [..., "--quantization", "fp8"],                  "w_bytes": 1, "kv_bytes": 2},
    "fp8kv":  {"flags": [..., "--kv-cache-dtype", "fp8"],                "w_bytes": 2, "kv_bytes": 1},
    "fp8wkv": {"flags": [..., "--quantization", "fp8", "--kv-cache-dtype", "fp8"], "w_bytes": 1, "kv_bytes": 1},
}
MAIN_PRECISIONS = ["bf16", "fp8w", "fp8kv", "fp8wkv"]   # run by every experiment
```
- **`flags`:** options added to `vllm serve`.
- **`w_bytes`, `kv_bytes`:** bytes per weight and per KV value, used by E0 and the analysis.
- **`weight_bytes(model, precision, kind)`:** weight bytes with the **embedding / lm_head in
  BF16** (`--quantization fp8` quantizes linear layers only). `kind="memory"` = everything
  stored (E2), `kind="read"` = bytes read per decode step (E0, Table 19). Qwen3-4B FP8-W:
  4.39 GB, not 4.0 GB.
- **`ENGINE_ARGS`:** the same settings for `vllm.LLM(...)`, used by E4, E6 and E6b.

### 4.2 `common.serve_cmd`: one server command
```python
[vllm, "serve", <model>, "--port", ..., *PRECISIONS[p]["flags"],
 "--max-model-len", "4096", "--max-num-seqs", B,
 "--gpu-memory-utilization", 0.90/R, "--seed", "0", "--no-enable-prefix-caching",
 "--max-num-batched-tokens", "8192"]
```
- **`--max-num-seqs B`:** sets the **batch size**, the maximum number of requests processed
  together.
- **`--no-enable-prefix-caching`:** see Section 7, item 2.
- **`--max-num-batched-tokens 8192`:** tokens one engine step may process. With chunked
  prefill (always on in vLLM V1) it sets the prefill chunk size, so it is fixed (item 24).

### 4.3 `common.measure`: one measured run
1. **Warm-up:** sends `max(32, 2 x B x R)` requests (at most 1,000) **without measuring**, so
   every batch shape and CUDA graph is ready.
2. Starts `power_logger.py` in the background, and a `MetricsPoller` that records the running
   requests and KV-cache usage from `/metrics` **every 0.2 s**.
3. Waits 3 s.
4. **Measurement:** `vllm bench serve` on ShareGPT requests with `--ignore-eos`, so every
   request generates exactly the same number of tokens in every precision.
5. Waits 3 s, stops the logger and the poller.
6. Saves `bench.json`, `power.csv`, `metrics.csv` and `meta.json` (which also records the
   attention backend and `max_num_batched_tokens`).
7. Rests 30 s so the temperature recovers before the next run.

### 4.4 `power_logger.py`: power recording
Every 50 ms it writes one line to `power.csv` with:
- the power as read by NVML (W), which is an average over part of the time;
- the **instantaneous power** `power_inst_W` (W), on Hopper with a recent driver (empty if
  unsupported);
- the cumulative hardware energy counter (mJ), the **main energy value**;
- **`clk_reasons`: why the driver is holding the clock down** (bit mask): `0x4` power cap,
  `0x20`/`0x40` thermal, `0x8`/`0x80` hardware slowdown. `parse.py` turns it into the share of
  samples limited by power (`pct_power_capped`) and by temperature (`pct_thermal`), shown in
  Tables 9 and 18. **This is what supports the finding** that the 350 W limit really acts and
  that the clock drop is not thermal;
- SM and memory clocks, temperature, memory used, power limit, utilisation, CPU load.

```python
next_t += interval
time.sleep(max(0.0, next_t - time.time()))   # fixed schedule: exactly every 50 ms
```

### 4.5 `analysis/parse.py`: from raw files to numbers
**a) The measured window (`_window`):**
```python
end   = last moment in metrics.csv with running requests (running > 0)
start = end - duration          # duration = benchmark duration from bench.json
```
**b) Energy (`_energy`):**
```python
energy_J         = hardware counter (end - start)    # main value
energy_trapz_J   = trapezoid(power_W, t)             # cross-check, timeline and peak power
energy_check_diff_pct = difference in %              # WARNING above 3 %
```
**Why the counter is the main value:** Yang et al. (SC24) found that NVML's power reading on
A100 and H100 covers only about a quarter of the runtime, while the counter accumulates
continuously; runs last tens of seconds, so its mJ resolution does not matter. Without a
counter the trapezoid is used and `energy_source = trapezoid` is recorded.

**c) Metrics:**
```python
mJ_per_tok     = 1000 x energy_J / out_tokens
tok_per_J      = out_tokens / energy_J
mJ_per_tok_dyn = (energy_J - P_idle x window_s) / out_tokens x 1000   # energy above idle
```
**d) `summarize`:** groups the repeats of each configuration and reports the **median** and the
**IQR** (interquartile range) as the spread.

### 4.6 `analysis/bca.py`: Equation 2 (B_opt)
```python
T1   = throughput at batch 1
slo  = factor x ITL at batch 32            # strict = 2x, relaxed = 4x
eff  = T(B) / (T1 x B)                     # actual throughput / ideal linear throughput
ok   = the B with  ITL(B) <= slo  and  eff > 0.1
Bopt = the B with the highest T(B) among ok   # ties: the smaller B
```

### 4.7 `analysis/plot_e6.py`: bytes per token (Table 19) and energy per byte (Table 20)
```python
window         = from attention launch a_0 to launch a_(k x layers)    # k whole decode steps
bytes_per_tok  = DRAM bytes of all kernels in the window / (k x B)
analytic       = (weights read per step + B x context x KV per token) / B   # check: close to 1
pJ_per_byte    = (decode J/token BF16 - X) / (bytes/token BF16 - X)
```
The decode J/token comes from **E6b**, the bytes/token from E6, **for the same model,
precision, batch and lengths**. (It used to come from E1, which mixes prefill joules with
decode bytes.) If less than 5 % of the bytes were removed, the cell is left empty, because the
ratio would be noise divided by almost zero.

---

## 5. Where each result goes in the thesis

| Experiment | Outputs | Section |
|---|---|---|
| E0 | Figures 9, 10; Table 14 | 3.5 + 4 (theory vs measurement) |
| P1 | preflight, noise CV, idle power | Table 3-6 |
| **B0** | Table B0-1, **Table B0-2 (validation)**, Figure B0 | 3.7 (validation) + 4.1 |
| E1 | Fig. 1 (throughput vs B), Fig. 15 + Table 18 (energy, effective batch), Fig. 14 + Table 17 (FP8 vs BF16), Table 5 (B_opt) | 4: RQ1 |
| E2 | Tables 6, 7; Figure 12 | 4: RQ2 |
| E3 | Tables 8, 9; Figure 3 (Pareto), Figure 4 | 4: RQ3 |
| E4 | Table 10, Figure 13 | 4: RQ4 |
| E5 | Figure 5, Table 16 | 4: RQ4 |
| E6 | Table 12, Figure 7, **Table 19 (bytes/token)** | 4: explanation |
| E6b | **Table 21 (decode energy)**, Figure 16, **Table 20 (pJ/byte)** | 4: main contribution |
| all | Table 13 and the waterfall (Figure 8): what each technique adds | 4 + 5 |

---

## 6. Expected problems and fixes

| Problem | Symptom | Fix |
|---|---|---|
| no sudo, or clock changes not allowed | FAIL in `p1_setup_check` | E3 impossible: change provider. E1, E2, E4 still run (with a warning) |
| MPS not allowed (some containers) | FAIL "MPS daemon" | run E2 with `--modes timeslice` only and state it in the limitations |
| Llama is gated | 401 / 403 on download | accept the licence on Hugging Face, then `hf auth login` |
| a flag is missing in your vLLM | FAIL "vllm serve flag ..." | change its name in `config.py` (`EXTRA_SERVE_FLAGS` or `BENCH_EXTRA_FLAGS`) |
| a replica does not start | `ReplicaStartError` in the log | normal in E2: not enough memory; the maximum R is recorded |
| "KV cache scaling factor 1.0" with FP8-KV | in the vLLM log | no calibrated KV scales; E4 shows whether accuracy suffers. Mention it in 3.5 |
| counter and trapezoid differ by more than 3 % | `WARNING ... energy counter` | check `sample_interval_ms` (should be about 50) and that the logger did not stop |
| CV above 3 % | `p1_noise_check` | other programs, temperature, or a shared GPU |
| attention kernel not found | "no attention kernel found" | look at `kern_*.csv` and `plan_*.json`, then run with `ATTN_REGEX=regex:name` |
| ncu needed several passes | "WARNING: ncu used N replay passes" | shorten `METRICS` (keep bytes and time only) |
| "some kernels do not repeat a whole number of times" | Table 19 | the window contains prefill or is too short: raise `STEPS_ALL`, check `kernels_per_step` in `plan_*.json` |
| out of memory in E6 at batch 256 | OOM | lower `gpu_memory_utilization` in `e6_profile_decode.py`, or drop B = 256 |
| disk space | downloads about 70 GB + results | a machine with 150 GB or more |
| ShareGPT lengths differ from the papers | mean input/output about 220/210 | normal: vLLM filters very long/short conversations and the tokenizer differs. Report your measured values in Table 3-4 |

---

## 7. What changed from v6 to v10, and do I need to re-run?

| # | Change | Files | Why |
|---|---|---|---|
| 1 | **FP8-KV added** (`fp8kv`): BF16 weights with an FP8 KV cache | config, e1, e2, e4, e6, analysis | completes the 2 x 2 design and separates the KV effect from the weights (RQ1, gap 2) |
| 2 | **Prefix caching off** (`--no-enable-prefix-caching`) | config | warm-up and repeats send **the same prompts**; vLLM cached them, so later repeats skipped prefill and looked cheaper and faster |
| 3 | **Energy window = actual serving time** | parse.py | the window used to start with the benchmark **program**, including seconds of loading and tokenizing ShareGPT with the GPU idle |
| 4 | trapezoid as main value, counter as check (**replaced by item 14**) | parse.py | matched Equation 3.2 and Ma et al. at the time |
| 5 | **Samples exactly every 50 ms** | power_logger.py | samples used to drift to 55-60 ms |
| 6 | **B_opt = highest T(B) among all allowed B** | bca.py | follows Equation 2 exactly; it used to stop at the first B that broke a condition |
| 7 | **Bytes per token for the whole step + joules per byte** | e6_profile.sh, plot_e6.py | only attention was measured before, not the weights (the largest share of bytes) |
| 8 | **E6 at mid-generation** + `IN_LEN/OUT_LEN` + `NCU_CLOCK` | e6 | it used to profile around step 55 while the model assumed a context of 461 |
| 9 | **Runs without sudo continue with a warning** | common.py | E1 used to stop if sudo was not allowed |
| 10 | **New experiment B0** (OPT-1.3B FP16 + energy) | b0_baseline_opt.py, plot_b0.py | baseline: reproduce Recasens et al. on your GPU before anything new, and add energy |
| 11 | **"Requests reached both replicas" check** now checks real requests | p1_preflight.py | the old check passed even if one replica was idle |
| 12 | **Idle power = median of 10 s windows** + spread, CV and a warning if another process uses the GPU | common.py, p1_setup_check.sh | the old mean was moved by any spike and by the first seconds after work |
| 13 | **New experiment E6b**: decode-only energy by difference; Table 20 uses it | e6b_decode_energy.py, plot_e6b.py, plot_e6.py | Table 20 used to divide serving energy (with prefill) by decode-only bytes |
| 14 | **Hardware counter is the main energy value**, trapezoid as check, threshold 3 % | parse.py, config.py | NVML power covers about a quarter of the runtime on H100 (Yang et al., SC24) |
| 15 | **Instantaneous power column** `power_inst_W` | power_logger.py | the field used by the Token-Energy Law paper |
| 16 | **Unified lengths 220 / 210** for E0, E6, E6b (`DECODE_IN_LEN/OUT_LEN`) | config.py, e6, e0 | the code used 161/338 and the thesis 220/210 (knee values then 167/83/334/167, superseded by item 22) |
| 17 | **E2: computed R_max** + default precisions BF16 and FP8-W+KV | e2_replication.py, config.py | vLLM can start without enough KV memory for B_opt and silently run a smaller batch |
| 18 | **ncu: `--clock-control none` and `--cache-control none`** + warning if more than one pass | e6_profile.sh | the default was base (contradicting the thesis), and the L2 flush inflated the bytes |
| 19 | **Attention kernel chosen from nsys**, KV-write kernels excluded, Table 12 grouped by name, 10 launches instead of 5 | e6_plan.py, e6_profile.sh, plot_e6.py | the old regex also caught the KV-write kernel and mixed it with attention |
| 20 | **ncu window trimmed to whole steps**, kernels per step from nsys | plot_e6.py, e6_profile.sh | the window started and ended mid-step, so lm_head was counted in the wrong proportion |
| 21 | **`/metrics` polled every 0.2 s** instead of 1 s | common.py, config.py | the end of the energy window could be off by up to 1 s (up to about 2 % error) |
| 22 | **Weights: lm_head/embedding stay BF16 under FP8-W** (`config.weight_bytes`) | config.py, e0, e2, plot_e6, plot_e1 | Qwen3-4B FP8-W weights are about 4.4 GB, not 4.0. Knee values now 167 / 92 / 334 / 183 |
| 23 | **Clock-event reasons** `clk_reasons` + their share in the tables | power_logger.py, parse.py, plot_e1_energy, plot_e3 | without them, power-limit throttling cannot be told from thermal throttling |
| 24 | **`--max-num-batched-tokens 8192` fixed** in every run and saved in meta | config.py, common.py, e6, e6b | it sets the chunked-prefill size, so it must be the same everywhere |
| 25 | **Effective batch** in Table 18 | plot_e1_energy.py | the last wave drains; at 512 there are only about 4 waves |
| 26 | **Noise check: 2,000 prompts and two servers** | p1_noise_check.py | 500 prompts gave short runs, and one server underestimated the noise |
| 27 | **E6b records the applied clock** and the power-cap/thermal shares | e6b_decode_energy.py | it recorded only the requested clock |
| 28 | **Attention profiling split in two runs**: bytes in one pass, cache hits and stalls separately | e6_profile.sh, plot_e6.py | nine metrics need several passes, and with a warm cache later passes are wrong |
| 29 | **Narrower exclusion of cache kernels** (`reshape_and_cache`, `concat_and_cache`, `copy_blocks`, `swap_blocks`, `rotary`) | e6_plan.py, plot_e6.py | the word "cache" alone excluded FlashInfer's attention kernel (`BatchDecodeWithPagedKVCacheKernel`) |
| 30 | **ncu rows sorted by ID** before trimming; **attention backend** saved in meta.json | plot_e6.py, common.py | trimming relies on launch order; the backend decides the FP8-KV path |
| 31 | **Backend recorded in E6 and E6b too** (offline Python runs): `results/e6/backend_*.json`, a column in Table 12, `attention_backend` in E6b results, E6b log in `logs/e6b_*.log` | e6_profile.sh, e6b_decode_energy.py, plot_e6.py | every experiment documented the same way |

**Do I need to re-run the E1 runs I already did?**
- **Item 3 (window):** applied **automatically** when the new analysis runs on your old files,
  because `metrics.csv` is saved. No re-run needed.
- **Item 2 (prefix caching):** needs a **re-run**. To see whether it affected you, compare
  `ttft_p50_ms` between rep 0 and rep 1 of the same configuration in your old results: if rep 1
  is clearly faster, caching was on. **FP8-KV has to be run anyway**, so the best choice is to
  re-run all of E1 with the new version, so that all four precisions are measured under the same
  conditions.

---

## 8. Sending results for analysis

Profiler reports are large and their numbers are already in the CSV files, so archive the
results without them:
```bash
cd ~/thesis_exp
tar czf results_stage2.tar.gz results/ logs/ --exclude='*.ncu-rep' --exclude='*.nsys-rep' --exclude='*.sqlite'
ls -lh results_stage2.tar.gz          # should be tens of MB
```
Copy it to your laptop (`scp user@IP:~/thesis_exp/results_stage2.tar.gz .`). **Copy the
results to your laptop every day**, even when you are not sending them: if the rented machine
is deleted, they are lost.
