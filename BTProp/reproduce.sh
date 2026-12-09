#!/usr/bin/env bash
# One command from a fresh machine to the results table: serve the models, run
# every stage on every dataset, evaluate with the paired bootstrap, and stop
# the servers it started. The run directory:
#   RUN/config.yaml            the settings of the run
#   RUN/results/results.md     every dataset x subset x method x metric, and the bootstrap
#   RUN/results/results.json   the same, for scripts
#   RUN/logs/                  one log per dataset, and servers/ for the model servers
#   RUN/<ds>/                  the stage outputs (reccon/io.py)
#
#   bash reproduce.sh                               # the four evaluation sets
#   DATASETS=hover SAMPLE=20 bash reproduce.sh      # a quick end-to-end check
#   DATASETS="ragtruth longbench_v2_mcq" bash reproduce.sh
#
# Each set searches what search.default_backends gives it (configs/reccon.yaml):
# Wikipedia for the four sets, the whole context for RAGTruth (context_full),
# LongBench v2's multiple choice reads its document and searches it (longbench_v2_mcq).
# SEARCH_BACKEND overrides that for every set.
# With a LongBench v2 set read whole (longbench_v2_mcq), the judge serves a
# 262144-token window and gpt-oss 131072 (stage 1 checks the windows). The
# results of an mcq set are RUN/<ds>/mcq_results.json.
#
# Local servers (serving/serve_vllm.sh), one GPU each by default:
#   JUDGE_GPUS   "0 1"   Qwen3.6-35B-A3B FP8, one replica per GPU behind serving/lb_proxy.py
#   GPTOSS_GPU   2       gpt-oss-20b, chain s2
#   GEN_GPU      3       the Layer-2 RL generator
# Two servers can share a GPU: give both the same GPU and set GPTOSS_MEM and
# GEN_MEM (the share of GPU memory each takes: GPTOSS_MEM=0.38 GEN_MEM=0.55 fit
# both on one 48 GB GPU).
#
# An endpoint given in the environment is used as it is and not started here,
# e.g. OpenRouter, where the reported chains ran:
#   JUDGE_URL=https://openrouter.ai/api/v1 JUDGE_API_KEY=... \
#   GPTOSS_URL=https://openrouter.ai/api/v1 GPTOSS_API_KEY=... bash reproduce.sh
# The same holds for GEN_URL and BM25_URL. BM25 is started from BM25_INDEX_DIR
# (default serving/bm25/data/wiki-2026-bm25; serving/bm25/README.md builds it)
# unless BM25_URL answers.
#
# Other settings: RUN (default runs/reproduce), DATASETS, SAMPLE, CONFIG,
# PY (python for the pipeline, default .venv/bin/python), VLLM_PY (python with
# vLLM), and HF_HOME.
set -euo pipefail
cd "$(dirname "$0")"
RUN=${RUN:-runs/reproduce}
DATASETS=${DATASETS:-"factchd hover ifqa futurex"}
JUDGE_GPUS=${JUDGE_GPUS:-"0 1"}; GPTOSS_GPU=${GPTOSS_GPU:-2}; GEN_GPU=${GEN_GPU:-3}
PY=${PY:-$([ -x .venv/bin/python ] && echo "$PWD/.venv/bin/python" || echo python)}
export PY
LOGS=$RUN/logs/servers
mkdir -p "$LOGS"

# what the sets need: Wikipedia (BM25), long windows (whole documents), and which
# ones eval/evaluate.py scores (qa and mcq sets are scored by run_pipeline.sh)
WIKI=0; LONG=0; EVAL_SETS=(); JUDGE_LEN=; GPTOSS_LEN=
for ds in $DATASETS; do
  b=$("$PY" -m reccon.config backend "$ds" --config "${CONFIG:-configs/reccon.yaml}")
  t=$("$PY" -m reccon.config task "$ds" --config "${CONFIG:-configs/reccon.yaml}")
  case $b in *wiki*) WIKI=1 ;; esac
  case $b in *context_full*)                     # whole documents: LongBench v2's need the long windows
    if grep -q '"context_id"' "data/$ds.json"; then LONG=1; fi ;; esac
  case $t in qa|mcq) ;; *) EVAL_SETS+=("$ds") ;; esac
done
if [ $LONG = 1 ]; then JUDGE_LEN=262144; GPTOSS_LEN=131072; fi

PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT INT TERM

start() { local name=$1; shift        # start a server in the background, log to $LOGS/$name.log
  echo "starting $name"
  "$@" > "$LOGS/$name.log" 2>&1 &
  PIDS+=($!); }

wait_for() { local name=$1 url=$2 pid=${3:-}   # until url answers; fails if the server died
  echo -n "waiting for $name "
  for _ in $(seq 1 360); do
    if curl -sf -o /dev/null "$url"; then echo " up"; return 0; fi
    if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then echo; echo "$name died, see $LOGS/$name.log"; exit 1; fi
    echo -n "."; sleep 10
  done
  echo; echo "$name did not come up within an hour, see $LOGS/$name.log"; exit 1; }

# retrieval
export BM25_URL=${BM25_URL:-http://127.0.0.1:8000}
if [ $WIKI = 1 ] && ! curl -sf -o /dev/null -XPOST "$BM25_URL/retrieve" -H 'Content-Type: application/json' -d '{"queries":["test"],"topk":1}'; then
  start bm25 env BM25_PORT="${BM25_URL##*:}" bash serving/bm25/serve.sh
  wait_for bm25 "$BM25_URL/docs" "${PIDS[-1]}"
fi

# the judge: one replica per GPU behind the load balancer
if [ -z "${JUDGE_URL:-}" ]; then
  backends=(); port=18120
  for g in $JUDGE_GPUS; do
    start "judge_gpu$g" env GPU="$g" PORT=$port ${JUDGE_LEN:+MAX_LEN=$JUDGE_LEN} bash serving/serve_vllm.sh judge
    backends+=(--backend "http://127.0.0.1:$port=1"); port=$((port + 1))
  done
  start judge_lb "$PY" serving/lb_proxy.py --port 18097 "${backends[@]}"
  export JUDGE_URL=http://127.0.0.1:18097/v1
  port=18120
  for g in $JUDGE_GPUS; do wait_for "judge_gpu$g" "http://127.0.0.1:$port/v1/models"; port=$((port + 1)); done
fi

# gpt-oss-20b for chain s2, and the generator for Layer 2
if [ -z "${GPTOSS_URL:-}" ]; then
  start gptoss env GPU="$GPTOSS_GPU" PORT=18098 ${GPTOSS_MEM:+GPU_MEM_UTIL=$GPTOSS_MEM} ${GPTOSS_LEN:+MAX_LEN=$GPTOSS_LEN} bash serving/serve_vllm.sh gptoss
  export GPTOSS_URL=http://127.0.0.1:18098/v1
  wait_for gptoss "$GPTOSS_URL/models" "${PIDS[-1]}"
fi
if [ -z "${GEN_URL:-}" ]; then
  start generator env GPU="$GEN_GPU" PORT=18081 ${GEN_MEM:+GPU_MEM_UTIL=$GEN_MEM} bash serving/serve_vllm.sh generator
  export GEN_URL=http://127.0.0.1:18081/v1
  wait_for generator "$GEN_URL/models" "${PIDS[-1]}"
fi

for ds in $DATASETS; do
  bash run_pipeline.sh "$ds" "$RUN"
done
if [ ${#EVAL_SETS[@]} -gt 0 ]; then
  "$PY" eval/evaluate.py "${EVAL_SETS[@]}" --run "$RUN" --config "$RUN/config.yaml" --bootstrap 10000 --out "$RUN/results"
fi
