#!/bin/bash
# Night-batch queue runner (ohhs hss_pytorch2.41). Usage: run_nb.sh LANES
cd /workspace/deepfake_jpeg || exit 1
export DEEPFAKE_GPU_UUID=GPU-81a30227-2356-d8aa-eb57-c325ffa60463 TORCH_HOME=/workspace/deepfake_jpeg/models/torch_cache
PY=.venv/bin/python; L=runs/nb_logs; mkdir -p $L; Q=${2:-scripts/nb_jobs.tsv}; C=$L/next_$(basename $Q .tsv).idx; [ -f $C ] || echo 0 > $C
claim(){ flock $L/q.lock bash -c 'i=$(cat '$C'); n=$(wc -l < '$Q'); if [ $i -ge $n ]; then echo -1; else echo $((i+1)) > '$C'; echo $i; fi'; }
one(){ N=$1; A=$2; log=$L/$N.log; echo "[$(date +%F' '%T)] start $N" >> $L/status.txt
  if [ -f runs/protection_test_$N/metrics.json ] && [ -f runs/$N/quality.json ]; then echo "[$(date +%T)] skip-done $N" >> $L/status.txt; return; fi
  rm -rf runs/$N runs/protection_test_$N
  { $PY scripts/protect_inswapper_e2e.py --run-name $N $A &&
    VARS=$($PY scripts/prepare_inswapper_stress.py runs/$N) &&
    $PY scripts/run_inswapper_test.py runs/$N --run-name protection_test_$N --variants $VARS &&
    $PY scripts/evaluate.py runs/protection_test_$N &&
    $PY scripts/measure_input_quality.py runs/$N --color-managed --variants random previous protected_generator_identity protected_generator_identity_q85 &&
    $PY scripts/jpeg_diag.py runs/$N runs/$N/jpeg_diag.json; } > $log 2>&1
  rc=$?; echo "[$(date +%F' '%T)] end $N rc=$rc" >> $L/status.txt; }
lane(){ if [ -n "${GPUS:-}" ]; then set -- $GPUS; n=$#; k=$(( ${LANE_IDX:-0} % n + 1 )); export DEEPFAKE_GPU_UUID=${!k}; fi
  while true; do i=$(claim); [ "$i" = "-1" ] && break; line=$(sed -n "$((i+1))p" $Q); one "${line%%$'\t'*}" "${line#*$'\t'}"; done; }
echo "[$(date +%F' '%T)] ALL START lanes=$1 queue=$Q jobs=$(wc -l < $Q)" >> $L/status.txt
for k in $(seq 1 ${1:-5}); do LANE_IDX=$((k-1)) lane & sleep 20; done; wait
echo "[$(date +%F' '%T)] ALL DONE queue=$Q" >> $L/status.txt
