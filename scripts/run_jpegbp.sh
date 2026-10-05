#!/bin/bash
# JPEG-bypass ablation: 6 runs, 2 lanes. Full pipeline per run.
cd /home/guest/VI001/vi005/deepfake_jpeg || exit 1
export DEEPFAKE_GPU_UUID=GPU-736e469e-71b5-4a8e-dd06-b62694fd3c7f
PY=.venv/bin/python
W=runs/protection_inswapper_e2e_sparse4_20261001/protected_generator_identity.png
G=runs/jpeg_diag_20261005/diag_sparse4.json
L=runs/jpegbp_logs; mkdir -p $L
COMMON="--steps 96 --step-size .2 --epsilon 4 --changed-fraction .001 --modes generator_identity --eot-shift .75 --robust-objective soft_worst --warm-start $W"
V3="raw jpeg85 resize1152"; VM="raw jpeg75 jpeg85 jpeg95 resize1152"
one(){ N=$1; shift; log=$L/$N.log; echo "[$(date +%T)] start $N" >> $L/status.txt
  { $PY scripts/protect_inswapper_e2e.py --run-name $N $COMMON "$@" &&
    VARS=$($PY scripts/prepare_inswapper_stress.py runs/$N) &&
    $PY scripts/run_inswapper_test.py runs/$N --run-name protection_test_$N --variants $VARS &&
    $PY scripts/evaluate.py runs/protection_test_$N &&
    flock /tmp/jpegbp_quality.lock $PY scripts/measure_input_quality.py runs/$N --color-managed --variants random previous protected_generator_identity protected_generator_identity_q85 &&
    $PY scripts/jpeg_diag.py runs/$N runs/$N/jpeg_diag.json; } > $log 2>&1
  echo "[$(date +%T)] end $N rc=$?" >> $L/status.txt; }
laneA(){ one jpegbp_E0_bpda --training-views $V3 --jpeg-backward bpda
         one jpegbp_E2_sigmoid --training-views $V3 --jpeg-backward dct_sigmoid --soft-tau .1
         one jpegbp_E4_sigmoid_multiq --training-views $VM --jpeg-backward dct_sigmoid --soft-tau .1; }
laneB(){ one jpegbp_E1_cubic --training-views $V3 --jpeg-backward dct_cubic
         one jpegbp_E3_gain --training-views $V3 --jpeg-backward dct_gain --jpeg-gain-file $G
         one jpegbp_E5_bpda_multiq --training-views $VM --jpeg-backward bpda; }
echo "[$(date +%T)] ALL START" > $L/status.txt
laneA & laneB & wait
echo "[$(date +%T)] ALL DONE" >> $L/status.txt
