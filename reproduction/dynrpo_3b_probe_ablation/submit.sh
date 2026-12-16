#!/usr/bin/env bash
set -euo pipefail
umask 077
root="${1:?shared directory}"
stage="${2:?stage}"
part="${3:-debug}"
minutes="${4:-30}"
case "$part" in debug|debug,acd_u,acd_ue|debug,acd_u) [[ "$minutes" == 30 ]] ;; acd_u|acd_ue|acd_u,acd_ue) [[ "$minutes" =~ ^[1-9][0-9]*$ && "$minutes" -le 240 ]] ;; *) exit 21 ;; esac
case "$stage" in collect|features|fit|resume|lrcheck) ;; *) exit 24;; esac
test ! -e "$root/results/reduced-lr/complete.json" || { echo "Fits and robustness check complete";exit 0; }
cd "$(dirname "$0")"
code="$(pwd -P)"
[[ "$code" == "$root"/releases/* && "$root" == /data/user/"$USER"/experiments/dynrpo-3b-probe-ablation-* ]]
mkdir -p "$root"/{logs,results,cache,tmp,data}
[[ "$(findmnt -T "$root" -n -o FSTYPE)" == nfs ]]
[[ -f "$root/login-shared-marker" ]] || printf 'shared login %s %s\n' "$(hostname)" "$(date -Is)" > "$root/login-shared-marker"
sha256sum -c SHA256SUMS
exec 8>"$root/submit.lock"
flock -n 8
queued=$(squeue -u "$USER" -h --name=dynrpo3-ablate -o '%i')
test -z "$queued" || { echo 'Already queued or running';exit 2; }
flock -n "$root/writer.lock" true
marker=$(sha256sum "$root/login-shared-marker" |cut -d' ' -f1)
jid=$(sbatch --parsable -p "$part" --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=8 --mem=64G --time="$minutes" --export=NONE --job-name=dynrpo3-ablate --output="$root/logs/%j.log" --error="$root/logs/%j.log" "$code/debug.sh" "$root" "$stage" "$code" "$minutes" "$marker")
echo "$(date -Is) $jid $stage $code $part $minutes" |tee -a "$root/logs/submissions.txt"
