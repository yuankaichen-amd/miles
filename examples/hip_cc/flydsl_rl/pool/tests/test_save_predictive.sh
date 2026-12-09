#!/bin/bash
# Offline check of save_predictive (run_glm53_hip_cc_rl.sbatch) on a 4-minute "allocation":
# steps end every 25 s; a save estimate of 1 min and no safety margin must trigger during the step
# that ends before limit - (step + save), never earlier, and the fallback must fire when no step ends.
set -uo pipefail
SB=$(dirname "$0")/../../../scripts/run_glm53_hip_cc_rl.sbatch
T=$(mktemp -d)
eval "$(sed -n '/^save_predictive() {/,/^}/p' "${SB}")"
docker() { :; }; CNAME=test
fail=0

# Case 1: steps every 25 s. limit 240 s, save 60 s: the trigger must come at the first step end e with
# e + 50 + 60 > 240, i.e. e > 130 s, so at the step ending ~150 s (6th), not before 130 s.
export RUN_LOG_DIR=${T}/a CKPT_DIR=${T}/a LATEST=${T}/a/latest TIME_LIMIT_MIN=4 SAVE_EST_MIN=1 SAVE_SAFETY_MIN=0 \
  SAVE_MARGIN_MIN=0 SAVE_POLL_S=1 STEP_EST_MIN=1
mkdir -p "${RUN_LOG_DIR}"; : > "${RUN_LOG_DIR}/train.log"; echo 0 > "${LATEST}"
JOB_START=$(date +%s)
( for i in $(seq 1 9); do sleep 25; echo "x 'perf/step_time': 25.0" >> "${RUN_LOG_DIR}/train.log"; done ) &
W=$!
( while [ ! -f "${CKPT_DIR}/SAVE_NOW" ]; do sleep 0.5; done; t=$(( $(date +%s) - JOB_START )); echo "${t}" > "${T}/a/trig"; sleep 2; echo 7 > "${LATEST}"; touch -d "+5 sec" "${LATEST}" ) &
save_predictive > "${T}/a/out" 2>&1
kill ${W} 2>/dev/null
trig=$(cat "${T}/a/trig")
cat "${T}/a/out"
if [ "${trig}" -gt 130 ] && [ "${trig}" -lt 160 ]; then echo "PASS case1 trigger at ${trig}s"; else echo "FAIL case1 trigger at ${trig}s (want 130-160)"; fail=1; fi
[ -f "${CKPT_DIR}/CHUNK_STOPPED" ] || { echo "FAIL case1 no CHUNK_STOPPED"; fail=1; }

# Case 2: no step ever finishes; fallback margin 3 min of a 4 min limit fires at ~60 s.
export RUN_LOG_DIR=${T}/b CKPT_DIR=${T}/b LATEST=${T}/b/latest SAVE_MARGIN_MIN=3
mkdir -p "${RUN_LOG_DIR}"; : > "${RUN_LOG_DIR}/train.log"; echo 0 > "${LATEST}"
JOB_START=$(date +%s)
( while [ ! -f "${CKPT_DIR}/SAVE_NOW" ]; do sleep 0.5; done; echo $(( $(date +%s) - JOB_START )) > "${T}/b/trig"; sleep 2; echo 7 > "${LATEST}"; touch -d "+5 sec" "${LATEST}" ) &
save_predictive > "${T}/b/out" 2>&1
trig=$(cat "${T}/b/trig"); grep -q "fallback" "${T}/b/out" || { echo "FAIL case2 not fallback"; fail=1; }
if [ "${trig}" -ge 59 ] && [ "${trig}" -le 63 ]; then echo "PASS case2 fallback at ${trig}s"; else echo "FAIL case2 at ${trig}s"; fail=1; fi
rm -rf "${T}"
exit ${fail}
