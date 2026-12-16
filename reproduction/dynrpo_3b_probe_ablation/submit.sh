#!/usr/bin/env bash
set -euo pipefail
umask 077
root="${1:?shared directory}"
stage="${2:?stage}"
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
jid=$(sbatch --parsable -p debug --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=00:30:00 --export=NONE --job-name=dynrpo3-ablate --output="$root/logs/%j.log" --error="$root/logs/%j.log" "$code/debug.sh" "$root" "$stage" "$code")
echo "$(date -Is) $jid $stage $code" |tee -a "$root/logs/submissions.txt"
