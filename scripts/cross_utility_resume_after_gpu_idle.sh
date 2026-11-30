#!/usr/bin/env bash
set -euo pipefail

root=/workspace/private/cross-utility
log="$root/med-weather-resume-20261130.log"
status="$root/med-weather-resume-20261130.status"

exec 9>"$root/med-weather-resume-20261130.lock"
flock -n 9 || { echo 'A resume worker is already running'; exit 1; }

gpu_idle() {
  local pids
  pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
  [[ -z "$pids" ]]
}

printf '%s waiting_for_gpu_idle\n' "$(date -u +%FT%TZ)" | tee "$status" "$log"
while :; do
  if gpu_idle; then
    sleep 60
    if gpu_idle; then
      break
    fi
  fi
  sleep 60
done

printf '%s resuming_evaluation\n' "$(date -u +%FT%TZ)" | tee -a "$status" "$log"
cd "$root"
if PYTHONPATH=/workspace/projects/a4/SafetyProject/src /opt/venv/bin/python \
    "$root/cross_utility_run_med_weather_sequence.py" >>"$log" 2>&1; then
  printf '%s complete\n' "$(date -u +%FT%TZ)" | tee -a "$status" "$log"
else
  code=$?
  printf '%s failed_exit_%s\n' "$(date -u +%FT%TZ)" "$code" | tee -a "$status" "$log"
  exit "$code"
fi
