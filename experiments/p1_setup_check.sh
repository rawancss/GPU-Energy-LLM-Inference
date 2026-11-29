#!/usr/bin/env bash
# Phase 1 - run this FIRST on the rented H100 PCIe (about 10 minutes).
# If any line says FAIL, fix it (or switch provider) before spending more GPU hours.
#   bash experiments/p1_setup_check.sh
set -u
cd "$(dirname "$0")/.."
mkdir -p results logs
OUT=results/setup_check.txt
: > "$OUT"
ok()   { echo "PASS  $1" | tee -a "$OUT"; }
fail() { echo "FAIL  $1" | tee -a "$OUT"; }

echo "== GPU ==" | tee -a "$OUT"
nvidia-smi --query-gpu=name,memory.total,driver_version,power.default_limit,power.min_limit,power.max_limit,clocks.max.sm --format=csv | tee -a "$OUT"
nvidia-smi -q > results/gpu_info.txt
nvidia-smi -q -d SUPPORTED_CLOCKS > results/supported_clocks.txt
nvidia-smi -q -d POWER > results/power_limits.txt
nvidia-smi --query-gpu=name --format=csv,noheader | grep -qi "pcie" && ok "GPU is an H100 PCIe" || fail "GPU name does not say PCIe - check what you rented"
nvidia-smi -q | grep -qi "MIG Mode" && nvidia-smi -q | grep -A1 -i "MIG Mode" | grep -qi "Enabled" && fail "MIG is enabled (GPU is split)" || ok "MIG not enabled"

echo "== root access ==" | tee -a "$OUT"
sudo -n true 2>/dev/null && ok "passwordless sudo" || fail "no passwordless sudo (needed for clocks/power)"
sudo -n nvidia-smi -pm 1 >/dev/null 2>&1 && ok "persistence mode on" || fail "cannot set persistence mode"
sudo -n nvidia-smi -lgc 1185,1185 >/dev/null 2>&1 && ok "SM clock lock works" || fail "SM clock lock NOT allowed"
sleep 2; nvidia-smi --query-gpu=clocks.sm --format=csv | tee -a "$OUT"
sudo -n nvidia-smi -rgc >/dev/null 2>&1 && ok "clock reset works" || fail "clock reset failed"
sudo -n nvidia-smi -pl 250 >/dev/null 2>&1 && ok "power cap works" || fail "power cap NOT allowed"
sudo -n nvidia-smi -pl 350 >/dev/null 2>&1

echo "== MPS ==" | tee -a "$OUT"
export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-mps-log
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
nvidia-cuda-mps-control -d >/dev/null 2>&1 && ok "MPS daemon starts" || fail "MPS daemon does not start"
sleep 1; echo quit | nvidia-cuda-mps-control >/dev/null 2>&1

echo "== software ==" | tee -a "$OUT"
command -v vllm  >/dev/null && ok "vllm $(python -c 'import vllm;print(vllm.__version__)' 2>/dev/null)" || fail "vllm not installed"
command -v nginx >/dev/null && ok "nginx installed" || fail "nginx missing (sudo apt-get install -y nginx)"
command -v nsys  >/dev/null && ok "nsys installed" || fail "nsys missing (needed only for E6)"
command -v ncu   >/dev/null && ok "ncu installed"  || fail "ncu missing (needed only for E6)"
python -c "import pynvml" 2>/dev/null && ok "nvidia-ml-py installed" || fail "pip install nvidia-ml-py"
command -v lm_eval >/dev/null && ok "lm_eval installed" || fail "pip install lm-eval (needed for E4)"
[ -f data/ShareGPT_V3_unfiltered_cleaned_split.json ] && ok "ShareGPT dataset present" || fail "ShareGPT file missing in data/"
pip freeze > results/env.txt

echo "== idle power (about 2 min: 10 s settle + 12 windows of 10 s) ==" | tee -a "$OUT"
sudo -n nvidia-smi -rgc >/dev/null 2>&1; sleep 5      # default clocks, let the GPU go idle
python -c "import common; common.measure_idle_power(130)" | tee -a "$OUT"
echo "Saved: $OUT, results/gpu_info.txt, results/env.txt"
