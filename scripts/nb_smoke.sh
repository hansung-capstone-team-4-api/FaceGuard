cd /workspace/deepfake_jpeg; export DEEPFAKE_GPU_UUID=GPU-81a30227-2356-d8aa-eb57-c325ffa60463 TORCH_HOME=/workspace/deepfake_jpeg/models/torch_cache; PY=.venv/bin/python
W=runs/protection_inswapper_e2e_sparse4_20261001/protected_generator_identity.png
rm -rf runs/smk_* runs/protection_test_smk_*
B="--steps 2 --modes generator_identity --eot-shift .75 --eot-random --robust-objective soft_worst --training-views raw jpegrand resize1152"
t(){ n=$1; shift; $PY scripts/protect_inswapper_e2e.py --run-name $n $B "$@" > /tmp/$n.log 2>&1; echo "$n rc=$? $(grep -o 'Error.*' /tmp/$n.log | tail -1)"; }
t smk_dense --epsilon 2 --dct-lowpass 2 --jpeg-backward dct_sigmoid
t smk_blk8 --epsilon 4 --changed-fraction .001 --block-size 8 --jpeg-backward dct_sigmoid
t smk_e8rs --epsilon 8 --changed-fraction .0005 --random-start --jpeg-backward bpda
t smk_full --epsilon 4 --changed-fraction .001 --warm-start $W --jpeg-backward dct_sigmoid --view-grad-norm --seed 1
python3 -c "
import json;m=json.load(open('runs/smk_full/manifest.json'));print([ (p['jpeg_q'],[ [round(v,2) for v in o] for o in p['offsets']]) for p in m['progress']]); print(m['ablation'])
d=json.load(open('runs/smk_dense/manifest.json'));print('dense artifacts', [(a['file'],round(a.get('psnr_db') or 0,2),a.get('changed_pixel_fraction')) for a in d['artifacts'][:2]])"
s=$(date +%s)
VARS=$($PY scripts/prepare_inswapper_stress.py runs/smk_full) && echo "vars: $VARS" | cut -c1-300 &&
$PY scripts/run_inswapper_test.py runs/smk_full --run-name protection_test_smk_full --variants $VARS > /tmp/smk_synth.log 2>&1 && echo synth_ok &&
$PY scripts/evaluate.py runs/protection_test_smk_full > /tmp/smk_eval.log 2>&1 && echo eval_ok &&
$PY scripts/measure_input_quality.py runs/smk_full --color-managed --variants random previous protected_generator_identity protected_generator_identity_q85 > /tmp/smk_q.log 2>&1 && echo quality_ok &&
$PY scripts/jpeg_diag.py runs/smk_full runs/smk_full/jpeg_diag.json > /dev/null 2>&1 && echo diag_ok
echo "eval pipeline seconds: $(( $(date +%s)-s ))"; tail -3 /tmp/smk_eval.log /tmp/smk_q.log | cut -c1-300
