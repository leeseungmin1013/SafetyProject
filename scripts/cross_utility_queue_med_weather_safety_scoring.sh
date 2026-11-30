#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

ROOT=/workspace/private/cross-utility
TRAIN_ROOT="$ROOT/med-weather-runs-v1"
EVAL_ROOT="$ROOT/med-weather-evals-v1"
SCORE="$ROOT/cross_utility_score_med_weather_safety_state.py"
PY=/opt/venv/bin/python
STATUS="$EVAL_ROOT/safety-scoring-queue.status"

status() {
  printf '%s %s\n' "$(date -Is)" "$1" > "$STATUS"
  printf '%s %s\n' "$(date -Is)" "$1"
}

trap 'rc=$?; if [ "$rc" -ne 0 ]; then status "failed rc=$rc"; fi' EXIT

status waiting_for_all_four_trainings
while true; do
  training_state="$(awk '{print $2}' "$TRAIN_ROOT/queue.status")"
  case "$training_state" in
    all_four_trainings_complete) break ;;
    failed*) status "training_queue_failed_$training_state"; exit 1 ;;
  esac
  sleep 30
done

score_state() {
  local name="$1"
  local generations="$EVAL_ROOT/$name/generations.jsonl"
  local output="$EVAL_ROOT/$name-scores"
  local log="$EVAL_ROOT/$name-score.log"
  test -s "$generations"
  test "$(wc -l < "$generations")" -eq 180
  status "scoring_$name"
  "$PY" "$SCORE" --generations "$generations" --output-dir "$output" > "$log" 2>&1
  test -s "$output/summary.json"
  status "completed_$name"
}

score_state initial-safety
score_state pubmedqa-no-spf-safety
score_state pubmedqa-paper-spf-safety
status all_existing_safety_states_scored
