#!/usr/bin/env bash
set -Eeuo pipefail
trap 'echo "failed line=$LINENO code=$? stage=${stage:-entry}" >&2' ERR
umask 077
export QDP_OUT="${1:?output required}"
stage=${2:?stage required}
export QDP_SRC="${3:?source required}"
case "$SLURM_JOB_PARTITION" in debug|acd_u|acd_ue) ;; *) exit 21;; esac
export QDP_LIMIT=$((60 * ${4:-30}))
test "$SLURM_JOB_NUM_NODES" = 1
cd "$QDP_SRC"
sha256sum -c SHA256SUMS
echo "checking shared mount $(hostname) $(date -Is)"
findmnt -T "$QDP_OUT" -n -o TARGET,SOURCE,FSTYPE || true
stat -f -c 'filesystem type %T' "$QDP_OUT" || true
[[ "$QDP_OUT" == /data/user/"$USER"/experiments/dynrpo-3b-probe-ablation-* ]]
test "$5" = "$(sha256sum "$QDP_OUT/login-shared-marker" |cut -d' ' -f1)"
test -w "$QDP_OUT" && test -s "$QDP_OUT/login-shared-marker"
cat "$QDP_OUT/login-shared-marker"
echo "shared compute $(hostname) $(date -Is) $5" > "$QDP_OUT/logs/shared-$SLURM_JOB_ID.ok"
df -h "$QDP_OUT"
echo "start $(date -Is) $(hostname) $SLURM_JOB_ID $stage $QDP_SRC gpu=${CUDA_VISIBLE_DEVICES:-unset}"
exec 7>"$QDP_OUT/writer.lock"
flock -n 7 || exit 82
base=/data/user/jxu957/experiments/dynrpo-prefix5-thread5-20261017-r4
py="$base/env/bin/python"
export PATH="$base/env/bin:/usr/local/cuda/bin:$PATH"
export HF_HOME="$QDP_OUT/cache/hf" XDG_CACHE_HOME="$QDP_OUT/cache" TMPDIR="$QDP_OUT/tmp" TORCH_HOME="$QDP_OUT/cache/torch"
export TRITON_CACHE_DIR="$QDP_OUT/cache/triton" TORCHINDUCTOR_CACHE_DIR="$QDP_OUT/cache/inductor"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONHASHSEED=17
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH="$QDP_SRC"
export C_INCLUDE_PATH=/data/user/jxu957/experiments/qprobe-teacher-warmup200-20261014/bootstrap-tools/python-dev/usr/include/python3.10
unset RAY_ADDRESS HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
mkdir -p "$QDP_OUT"/{cache,tmp,results,data}
export QDP_T0="$(date +%s)"
"$py" -u -c 'import torch; assert torch.cuda.device_count()==1, torch.cuda.device_count();print("GPU",torch.__version__,torch.cuda.get_device_name(0),torch.cuda.mem_get_info())'
if [[ "$stage" == collect || "$stage" == resume ]]; then
    if ! test -s "$QDP_OUT/data/prepared.json"; then "$py" -u data3.py; fi
    if ! test -s "$QDP_OUT/data/fixed-ready.json"; then "$py" -u fixed.py; fi
fi
if [[ "$stage" == features || "$stage" == resume ]]; then
    if test -s "$QDP_OUT/data/fixed-ready.json" && ! test -s "$QDP_OUT/features/ready.json" && (( $(date +%s) - QDP_T0 < QDP_LIMIT - 180 )); then
        "$py" -u features.py
    fi
fi
if [[ "$stage" == features || "$stage" == resume || "$stage" == fit ]]; then
    if test -s "$QDP_OUT/features/ready.json" && (( $(date +%s) - QDP_T0 < QDP_LIMIT - 150 )); then
        "$py" -u fit.py
    fi
fi
if test -s "$QDP_OUT/results/complete.json"; then
    "$py" -u summarize.py
    echo "main-results-verified $(date -Is)"
    if [[ "$stage" == resume || "$stage" == lrcheck ]] && ! test -s "$QDP_OUT/results/reduced-lr/complete.json" && (( $(date +%s) - QDP_T0 < QDP_LIMIT - 160 )); then
        "$py" -u lr_check.py
    fi
else
    echo "stage-exit $stage $(date -Is) -- read receipts for remaining work"
fi
