#!/usr/bin/env bash
# Download the dataset and all models ONCE, right after you clone, while you set up the rest.
# (~70 GB in total; run inside tmux).   bash experiments/p1_download.sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p data
if [ ! -f data/ShareGPT_V3_unfiltered_cleaned_split.json ]; then
  hf download anon8231489123/ShareGPT_Vicuna_unfiltered ShareGPT_V3_unfiltered_cleaned_split.json \
     --repo-type dataset --local-dir data 2>/dev/null || \
  huggingface-cli download anon8231489123/ShareGPT_Vicuna_unfiltered \
     ShareGPT_V3_unfiltered_cleaned_split.json --repo-type dataset --local-dir data
fi
for M in Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B meta-llama/Llama-3.1-8B-Instruct Qwen/Qwen3-14B facebook/opt-1.3b; do
  echo "== $M =="
  hf download "$M" 2>/dev/null || huggingface-cli download "$M"
done
echo "done"
