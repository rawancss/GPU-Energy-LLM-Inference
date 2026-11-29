#!/usr/bin/env bash
# E6 - profiling to explain WHY the results happen (Phase 7). About 6-10 GPU hours.
#   bash experiments/e6_profile.sh                       # main model, all steps
#   PRECS="bf16 fp8wkv" BATCHES="64" bash experiments/e6_profile.sh   # a subset
#   IN_LEN=220 OUT_LEN=210 bash experiments/e6_profile.sh # defaults = config.DECODE_IN_LEN/OUT_LEN
#
# Three passes per (precision, batch):
#   1. nsys   timeline            -> results/e6/nsys_*.nsys-rep, kern_*.csv (kernel names/times)
#   2. ncu    attention kernels   -> results/e6/ncu_*.csv      (bytes/time, 1 pass: Table 12, Fig. 7)
#                                    results/e6/ncudetail_*.csv (cache hits, stalls: Table 12)
#   3. ncu    ALL kernels, a few  -> results/e6/ncu_all_*.csv  (bytes per token, Table 19,
#             decode steps            and energy per byte when E1 results exist)
#
# ncu settings (both stated in the thesis, Section 3.5.2):
#   --clock-control none : keep the driver's default clocks, as in the energy runs
#                          (ncu's own default locks the SM clock to BASE). NCU_CLOCK=base to change.
#   --cache-control none : do NOT flush L2 before every kernel (ncu's default "all" would count
#                          data that serving reads from L2 as DRAM traffic and inflate the bytes).
#   With no flush, the BYTES must come from ONE replay pass (later passes would find a warm
#   cache): the byte runs use short metric lists, and the script warns if ncu needs more
#   passes. Cache-hit and stall metrics come from a separate run (2b) and may use several.
# The attention kernel name and the number of kernels per forward pass are read from the
# nsys summary of step 1 (experiments/e6_plan.py); without it the defaults below are used.
set -u
cd "$(dirname "$0")/.."
OUT=results/e6; mkdir -p "$OUT"
MODEL=${MODEL:-qwen3-4b}
PRECS=${PRECS:-"bf16 fp8w fp8kv fp8wkv"}
BATCHES=${BATCHES:-"1 64 256"}
NCU_CLOCK=${NCU_CLOCK:-none}           # none | base
DO_NSYS=${DO_NSYS:-1}
export IN_LEN=${IN_LEN:-220} OUT_LEN=${OUT_LEN:-210}   # = config.DECODE_IN_LEN / DECODE_OUT_LEN
# Regex for the attention decode kernel. Check the names in results/e6/kern_*.csv after
# the first nsys run and change this if needed (FlashAttention / FlashInfer / paged names).
USER_ATTN_REGEX=${ATTN_REGEX:-}          # set ATTN_REGEX=... to force a name for every run
ATTN_REGEX_DEFAULT="regex:.*(attn|attention|flash|paged).*"
# Where to profile: near the MIDDLE of generation (context = IN_LEN + OUT_LEN/2), the same
# average context the analysis uses. Launches before that point are skipped:
#   attention: one launch per layer per step  -> layers x (OUT_LEN/2 + 10 warm-up steps)
#   all kernels: K kernels per forward pass (from nsys; default 13 per layer + 2)
#                -> skip K x (OUT_LEN/2 + 10), profile K x STEPS_ALL launches; the analysis
#                   trims the window to whole decode steps (plot_e6.py)
LAYERS=$(python -c "import config as C; print(C.MODELS['$MODEL']['layers'])")
SKIP=${SKIP:-$(( LAYERS * (OUT_LEN / 2 + 10) ))}
STEPS_ALL=${STEPS_ALL:-8}
ATTN_COUNT=${ATTN_COUNT:-10}

# attention kernel, run A: bytes + time + DRAM %, short enough for ONE replay pass
METRICS=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,\
dram__throughput.avg.pct_of_peak_sustained_elapsed
# attention kernel, run B (separate run): cache hits, stalls, SM use. It may need several
# replay passes; that is fine because no bytes are taken from it.
METRICS_DETAIL=sm__throughput.avg.pct_of_peak_sustained_elapsed,\
lts__t_sector_hit_rate.pct,l1tex__t_sector_hit_rate.pct,\
smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,\
sm__warps_active.avg.pct_of_peak_sustained_active
METRICS_ALL=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum
NCU="sudo -E env PATH=$PATH ncu --target-processes all --clock-control $NCU_CLOCK --cache-control none"

check_passes() {   # warn if ncu needed more than one replay pass (cache not flushed!)
  local n
  n=$(grep -Eo '[0-9]+ pass(es)?' "$1" | grep -Eo '[0-9]+' | sort -n | tail -1)
  if [ -n "$n" ] && [ "$n" -gt 1 ]; then
    echo "WARNING: ncu used $n replay passes ($1). With --cache-control none the later passes"
    echo "         see a warm L2. Shorten the metric list so that one pass is enough."
  fi
}

mkdir -p "$OUT"
# remember the settings for the analysis (context length used for the analytic FLOPs)
echo "{\"in_len\": $IN_LEN, \"out_len\": $OUT_LEN, \"ncu_clock\": \"$NCU_CLOCK\", \"ncu_cache\": \"none\", \"skip\": $SKIP, \"steps_all\": $STEPS_ALL}" > "$OUT/profile_settings.json"
echo "E6: model=$MODEL precisions=[$PRECS] batches=[$BATCHES] IN_LEN=$IN_LEN OUT_LEN=$OUT_LEN clock=$NCU_CLOCK"
for PREC in $PRECS; do
  for B in $BATCHES; do
    TAG=${MODEL}_${PREC}_b${B}
    if [ "$DO_NSYS" = "1" ]; then
      echo "== 1/3 nsys $TAG =="
      nsys profile -o "$OUT/nsys_$TAG" --force-overwrite true --trace=cuda,nvtx,osrt \
        --gpu-metrics-devices=0 \
        python experiments/e6_profile_decode.py "$B" "$PREC" "$MODEL" 2>&1 | tee "$OUT/nsys_$TAG.log"
      nsys stats --report cuda_gpu_kern_sum --format csv --output "$OUT/kern_$TAG" \
        "$OUT/nsys_$TAG.nsys-rep" >/dev/null
    fi
    # attention kernel name + kernels per forward pass from the nsys summary
    PLAN=$(python experiments/e6_plan.py "$OUT/kern_$TAG" "$LAYERS" 2>/dev/null)
    if [ -n "$PLAN" ]; then
      ATTN_REGEX=${PLAN% *}; K=${PLAN##* }
    else
      ATTN_REGEX=$ATTN_REGEX_DEFAULT; K=$(( LAYERS * 13 + 2 ))
      echo "WARNING: no nsys summary for $TAG - generic attention regex, K=$K kernels/step"
    fi
    [ -n "$USER_ATTN_REGEX" ] && ATTN_REGEX=$USER_ATTN_REGEX
    SKIP_ALL_T=${SKIP_ALL:-$(( K * (OUT_LEN / 2 + 10) ))}
    COUNT_ALL_T=${COUNT_ALL:-$(( K * STEPS_ALL ))}
    echo "   attention kernel: $ATTN_REGEX   kernels per step: $K"
    echo "{\"attn_regex\": \"${ATTN_REGEX//\\/\\\\}\", \"kernels_per_step\": $K, \"skip_all\": $SKIP_ALL_T, \"count_all\": $COUNT_ALL_T}" > "$OUT/plan_$TAG.json"
    echo "== 2/3 ncu attention $TAG =="
    $NCU --metrics "$METRICS" --kernel-name "$ATTN_REGEX" \
      --launch-skip "$SKIP" --launch-count "$ATTN_COUNT" -o "$OUT/ncu_$TAG" -f \
      python experiments/e6_profile_decode.py "$B" "$PREC" "$MODEL" 2>&1 | tee "$OUT/ncu_$TAG.log"
    check_passes "$OUT/ncu_$TAG.log"
    # attention backend vLLM picked in this offline run (same choice as the server)
    BACKEND=$(python -c "import sys, common; print(common.attention_backend_from_log(sys.argv[1]) or common.attention_backend_from_log(sys.argv[2]) or '')" "$OUT/nsys_$TAG.log" "$OUT/ncu_$TAG.log")
    echo "{\"attention_backend\": \"$BACKEND\"}" > "$OUT/backend_$TAG.json"
    echo "   attention backend: ${BACKEND:-not found in log}"
    ncu --import "$OUT/ncu_$TAG.ncu-rep" --csv --page raw > "$OUT/ncu_$TAG.csv"
    echo "== 2b/3 ncu attention details (cache hits, stalls) $TAG =="
    $NCU --metrics "$METRICS_DETAIL" --kernel-name "$ATTN_REGEX" \
      --launch-skip "$SKIP" --launch-count "$ATTN_COUNT" -o "$OUT/ncudetail_$TAG" -f \
      python experiments/e6_profile_decode.py "$B" "$PREC" "$MODEL"
    ncu --import "$OUT/ncudetail_$TAG.ncu-rep" --csv --page raw > "$OUT/ncudetail_$TAG.csv"
    echo "== 3/3 ncu all kernels $TAG =="
    $NCU --metrics "$METRICS_ALL" \
      --launch-skip "$SKIP_ALL_T" --launch-count "$COUNT_ALL_T" -o "$OUT/ncu_all_$TAG" -f \
      python experiments/e6_profile_decode.py "$B" "$PREC" "$MODEL" 2>&1 | tee "$OUT/ncu_all_$TAG.log"
    check_passes "$OUT/ncu_all_$TAG.log"
    ncu --import "$OUT/ncu_all_$TAG.ncu-rep" --csv --page raw > "$OUT/ncu_all_$TAG.csv"
  done
done

# Replica overlap timeline (Figure 6): GPU metrics for the whole device while
# 1 vs 2 replicas serve the same load. While E2's best setup is serving, run:
echo "For Figure 6: while replicas are serving, run"
echo "  nsys profile --gpu-metrics-devices=0 --duration 60 -o $OUT/nsys_replicas_R2 sleep 60"
echo "and take a screenshot of the GPU-metrics rows (SM active, DRAM read) in Nsight Systems."
