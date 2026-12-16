# DynRPO frozen 3B probe experiments

This directory contains the one-GPU offline comparison for gpag E3(ii), E5 and ZDLA E7.
Use the existing HPC3 runtime at the path in `debug.sh` (Python 3.10, PyTorch 2.4, transformers 4.46.3, flash-attn 2.7, vLLM 0.6.3, PyArrow, NumPy, SciPy, scikit-learn and safetensors). The shared input files are read-only. No policy gradient or 7B run is requested.

## Protocol

- The official Qwen2.5-3B-Instruct actor stays frozen at revision aa8e72537993ba99e69dfaafa59ed015b17504d1. Ten historical chunks store the 5,120 warmup prompts, five sampled trajectories each and strict terminal EM. Source digests, trajectory identities and prompt token sequences are checked in `data3.py`.
- The original 512 probe diagnostic IDs are held out from fitting. Their five trajectories per question are sampled once using that same base actor, the original search protocol and corpus. A mixed group has one to four correct answers. The split is distinct from the balanced QA validation split. This is a new controlled offline measurement.
- Capture positions up to the actual prompt length and the first five generated tokens. Measure the residual after each of the 36 decoder blocks, starting at index zero and before final normalization. Cache the prompt once per group and isolate the five continuations in attention. `validate.py` cross-checks independent execution, gradients, metrics and complete group coverage on tiny examples.
- At L27, compare a linear readout, a two-linear-layer MLP with 128 GELU units, and QDP using an initialized copy of Qwen block 35 with a linear readout. Use the same full unpooled input positions in all three. Repeat QDP at every layer. All comparisons use the same strict labels, natural shuffled order per seed, trajectory BCE plus mixed-event BCE, 5 epochs with 100 Adam steps per epoch, cosine LR from 3e-5 to 3e-6, and EMA 0.99 at the end. The actor and retrieval model are never updated.
- Seeds 1729, 2718 and 3141 vary readout initialization and group order. Primary multilayer comparison averages the mixed probabilities of blocks 8, 17, 27 with equal weights within each seed. Also report all 36 equally weighted. The maximum of the sweep is exploratory. No diagnostic-driven stopping, threshold selection or ensemble tuning.
- `summarize.py` recomputes the scores from logits, validates hashes, and computes ROC-AUC, average precision, hits among the first 102 (20% rounded down, tied scores share places), paired differences and 95% stratified bootstrap intervals over held-out questions. Means and sample deviations are over three fits, not three independent collections of trajectories.

## Staging and recovery

On the source machine, from this folder with a clean checkout, use `python3 -B package.py > release.tgz`. Transfer only that archive and note the revision printed to stderr. Extract it under `$root/releases/$revision` on the authorized HPC3 shared filesystem and check `sha256sum -c SHA256SUMS`. Keep model data on the cluster. The source is loaded from the extracted folder, with pre-existing reproduction helpers from the same repository on the environment search path.

```sh
root=/data/user/$USER/experiments/dynrpo-3b-probe-ablation-20261216
cd "$root/releases/$revision"
bash submit.sh "$root" resume debug 30
```

For a normal queue, substitute `acd_u 180` for `debug 30`. A single multiparty queue request can also specify `debug,acd_u,acd_ue 30`. The script requests exactly one GPU and rejects concurrent jobs for the task. Use `collect` for the diagnostic only, `features` for extraction and fitting, `fit` for fitting only, or `resume` to pick up any unfinished stage after the previous allocation ends. A time-boundary exit is not completion. The receipts in data, features and results and the final `tables/audit.json` are definitive. Recheck the Slurm terminal state. Keep all examples, raw trajectories, and features on shared storage. Only transfer aggregate tables, file checksums, and small job receipts.

## Learning-rate check

One of the three MLP fits at the common LR produced a constant test score. Keep every observation in the primary table. As a separate post-hoc sensitivity check, `lr_check.py` repeats all three L27 heads with the same three seeds and 500 steps, lowering both LR endpoints tenfold. It writes to a separate directory and never picks a winning LR per head. The `resume` stage runs it after the primary sweep when time permits. Use `lrcheck` after the primary receipt if necessary.
