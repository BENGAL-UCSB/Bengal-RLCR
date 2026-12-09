#!/usr/bin/env bash
# ReCCon on one dataset, stages 1-5, then the evaluation:
#   1 chains -> 2 sub-claims -> 3 inconsistencies, crux, questions, verification
#   -> 4 Layer 2 on unsettled answers -> 5 per-chain judge -> eval
#
#   bash run_pipeline.sh DS RUN [TAG]        e.g. bash run_pipeline.sh hover runs/myrun
#
# Writes RUN/DS/ (reccon/io.py lists the files), the stage log RUN/logs/DS.log,
# and RUN/config.yaml, the settings of the run: a later call with different
# settings stops instead of mixing two configurations in one run. TAG
# suffixes the outputs of stages 3-5, so several versions can share one run.
# Every stage resumes: re-running after a stop continues where it left off.
#
# Settings: configs/reccon.yaml, or CONFIG=other.yaml. The servers are the
# config's endpoints; JUDGE_URL, GPTOSS_URL, GEN_URL and BM25_URL override
# them (reproduce.sh starts all of them). Environment:
#   STAGES          the stages to run (default "1 2 3 4 5 eval")
#   SAMPLE          run stage 1 on a random sample of this many statements
#                   (of this many questions for an mcq set)
#   SEARCH_BACKEND  overrides the set's search backend (search.default_backends):
#                   wiki for the four sets, context_full for ragtruth, and for
#                   longbench_v2_mcq the chains read the document and stages 2-5
#                   search it (context_own). The RAG setting of RAGTruth:
#                   SEARCH_BACKEND=context_own bash run_pipeline.sh ragtruth RUN
#   PY              the python to use (default .venv/bin/python, else python)
#
# The evaluation is eval/evaluate.py, or eval/mcq_eval.py for an mcq set
# (longbench_v2_mcq).
set -euo pipefail
DS=$1; RUN=$2; TAG=${3:-}
cd "$(dirname "$0")"
PY=${PY:-$([ -x .venv/bin/python ] && echo "$PWD/.venv/bin/python" || echo python)}
CONFIG=${CONFIG:-configs/reccon.yaml}
STAGES=${STAGES:-"1 2 3 4 5 eval"}
export PYTHONUNBUFFERED=1
TASK=$("$PY" -m reccon.config task "$DS" --config "$CONFIG")
# The search backend is part of a set's settings, kept in RUN/DS/search_backend:
# one run can hold sets with different backends, and a set goes on with its own.
LOCK=$RUN/$DS/search_backend
if [ ! -f "$LOCK" ] && [ -f "$RUN/search_backend" ] && [ -f "$RUN/$DS/chains.json" ]; then
  cp "$RUN/search_backend" "$LOCK"                     # a run from when the record was one per run
fi
B=
case " $STAGES " in *" "[1-5]" "*)                     # the evaluation alone searches nothing
  if [ -z "${SEARCH_BACKEND:-}" ] && [ -f "$LOCK" ]; then
    case $(cat "$LOCK") in *=*) ;; *) export SEARCH_BACKEND=$(cat "$LOCK")
      echo "$DS goes on with search backend $SEARCH_BACKEND ($LOCK)" ;; esac
  fi
  B=$("$PY" -m reccon.config backend "$DS" --config "$CONFIG" --run "$RUN")
  if [ -f "$LOCK" ] && [ "$(cat "$LOCK")" != "$B" ]; then
    echo "$RUN/$DS was run with search backend $(cat "$LOCK"), not $B (set SEARCH_BACKEND to match)"; exit 1
  fi ;;
esac
mkdir -p "$RUN/$DS" "$RUN/logs"
LOG=$RUN/logs/$DS$TAG.log
if [ ! -f "$RUN/config.yaml" ]; then
  cp "$CONFIG" "$RUN/config.yaml"
elif ! cmp -s "$CONFIG" "$RUN/config.yaml"; then
  echo "$CONFIG differs from $RUN/config.yaml, the settings this run was started with."
  echo "Use a new RUN, or CONFIG=$RUN/config.yaml to continue with the run's own settings."
  exit 1
fi
[ -z "$B" ] || echo "$B" > "$LOCK"
T=(--config "$CONFIG"); [ -n "$TAG" ] && T+=("--tag=$TAG")

run() { local label=$1; shift
  case " $STAGES " in *" $label "*) ;; *) return 0 ;; esac
  echo "--- $(date -u +%FT%TZ) $DS stage $label" | tee -a "$LOG"
  "$PY" "$@" >> "$LOG" 2>&1 || { echo "!! $DS stage $label failed, see $LOG" | tee -a "$LOG"; exit 1; }
  echo "    $DS stage $label ok $(date -u +%H:%M)" | tee -a "$LOG"; }

run 1 stages/1_chains.py "$DS" --run "$RUN" --config "$CONFIG" ${SAMPLE:+--sample "$SAMPLE"}
run 2 stages/2_claims.py "$DS" --run "$RUN" --config "$CONFIG"
run 3 stages/3_verify.py "$DS" --run "$RUN" "${T[@]}"
run 4 stages/4_layer2.py "$DS" --run "$RUN" "${T[@]}"
run 5 stages/5_judge.py "$DS" --run "$RUN" "${T[@]}"
case $TASK in
  qa)  run eval eval/qa_eval.py "$DS" --run "$RUN" ${TAG:+--tag "$TAG"} ;;
  mcq) run eval eval/mcq_eval.py "$DS" --run "$RUN" "${T[@]}" ;;
  *)   run eval eval/evaluate.py "$DS" --run "$RUN" "${T[@]}" ;;
esac
case " $STAGES " in *" eval "*) tail -n 8 "$LOG" ;; esac
