# Running Vernier on your own GPUs

Vernier is plain PyTorch with `torchrun` for multi-GPU training. It needs NVIDIA GPUs, the data release on a local
or network file system, and nothing else: no job scheduler is assumed.

**What has been tested.** Training, validation and rescoring ran on 2 and 8 NVIDIA A100 80 GB GPUs and on 2 NVIDIA
H100 80 GB GPUs, with Python 3.12 and the environment below. The H100 check started from a fresh copy of the
repository in a clean shell on a machine whose own Python was 3.10: `uv sync`, then the commands of this page
(Vernier-Det and Vernier-Prob for 100 steps on 2 GPUs, rescoring both, a run stopped with `SIGTERM` and resumed, one
GPU, and fp32). The paper's tables were scored on 8 H100 and on 8 A100 GPUs, with the same numbers to the printed
precision. GPUs with less than 80 GB have not been run.

## Environment

```bash
uv sync            # exact versions from uv.lock; or: pip install -e .
```

- Python 3.11 or newer. `uv sync` uses Python 3.12, the tested version (named in `.python-version`), and fetches it when the machine has none.
- On Linux, `torch==2.11.0` and `torchvision==0.26.0` come from the PyTorch CUDA 12.8 wheel index. The wheels bring
  their own CUDA libraries; the machine needs only an NVIDIA driver recent enough for CUDA 12.8 (see the PyTorch
  install notes for the minimum driver version).
- In a container, start it with the NVIDIA runtime (`docker run --gpus all ...`).

## Data

The release store is opened as a directory on a file system. The trainer must be told where it is and where to write
its run folders; neither has a default:

| | Argument | Or the variable |
|---|---|---|
| the training data | `--data /data/vernier-training_v1.1.zarr` | `VERNIER_RELEASE` |
| the output folder | `--out /scratch/runs` | `VERNIER_RUNS` |

The argument wins over the variable. The variables can be set in the environment (the job script, the container) or in
a `.env` file in the directory training is started from; copy `.env.example`. The examples below assume the two
variables are set.

A local disk or a network file system works. Object stores (S3, GCS) are not supported. Training reads the samples
in order, so sequential read throughput is what matters.

## Train

One GPU:

```bash
python -m vernier.train vernier_det run_name=my_det
```

Several GPUs on one node:

```bash
torchrun --standalone --nproc_per_node=8 -m vernier.train vernier_det run_name=my_det
```

Runs are written to `<output folder>/<run_name>_<timestamp>/`. Metrics are printed and appended to `stats.jsonl` in
the run folder.

### Weights & Biases

Optional. Log in once with `wandb login`, or set `WANDB_API_KEY` in the environment or in `.env`; then add
`--wandb-project <name>` (and `logger.entity=<your team>`, or `WANDB_ENTITY`). The trainer checks for the login before
it starts and stops with a message when there is none. With W&B on, each validation also logs sample figures; without
it no figure is rendered. Never pass the key on the command line: it would show in the
process list and the shell history.

### Batch size and precision

The configs are the paper's: 8 GPUs with 80 GB each, 280 samples per GPU for Vernier-Det and 140 for Vernier-Prob,
bf16 autocast and `torch.compile`.
The paper's Vernier-Prob runs used 4 larger GPUs with 280 samples each, which is the same global batch of 1,120.

- **Fewer or smaller GPUs:** lower `batch_size` (samples per GPU). The learning rate follows the global batch size
  (`optim.lr_scaling: sqrt`). A run with another global batch size is a different training run from the paper's.
- **No bf16 or no compile:** `trainer.amp=false trainer.compile=false`. fp32 needs more memory: Vernier-Det with 280
  samples does not fit in 80 GB, 140 do.
- **Memory used with bf16:** about 58 GB per GPU for Vernier-Det (280 samples) and 64 GB for Vernier-Prob (140).
- **Data loading:** the training log prints `data_wait`, the time a step waited for data. When it is a large part of
  the step time, raise `trainer.num_workers` (workers per GPU; 4 for Vernier-Det).

### Resuming

A run resumes from its last checkpoint when it is started again in the same run folder. Two ways:

```bash
# 1. Name the folder.
python -m vernier.train vernier_det load_dir=/scratch/runs/my_det_20260101_000000

# 2. Fix the folder suffix once, so every restart of the job builds the same folder name.
export VERNIER_RUN_TS=$(date -u +%Y%m%d_%H%M%S)
torchrun --standalone --nproc_per_node=8 -m vernier.train vernier_det run_name=my_det
```

`VERNIER_RUN_TS` replaces the timestamp in the folder name; any string works as long as it is the same on every
restart of the job: the job id under Slurm, a fixed value in the pod spec on Kubernetes.

### Preemption

On `SIGTERM` or `SIGINT` the trainer finishes the current step, writes a checkpoint and exits. Periodic checkpoints
(`trainer.save_every`) are the safety net when the grace period is too short for the save. Under `torchrun` the
launcher reports the signal, so the job's exit status is not 0 although the checkpoint was written.

If a run fails, for example when the GPU runs out of memory, the trainer prints the error, stops its data loader
workers and exits with status 1, so the job ends and frees its GPUs.

### Shared memory

The data loader workers pass batches through `/dev/shm`. At start-up the trainer prints the estimated need and warns
when it exceeds what is available. Give the job enough:

- Docker: `--shm-size=64g` (the default of 64 MB is far too small).
- Kubernetes: mount an `emptyDir` with `medium: Memory` at `/dev/shm`.
- Slurm: `/dev/shm` is the node's; request enough memory for the job.

Or lower `trainer.num_workers`, `trainer.prefetch_factor`, `val.num_workers` and `val.prefetch_factor`.

### A Slurm example

```bash
#!/bin/bash
#SBATCH --job-name=vernier_det
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
#SBATCH --time=24:00:00
#SBATCH --requeue

export VERNIER_RELEASE=/data/vernier-training_v1.1.zarr
export VERNIER_RUNS=/scratch/runs
export VERNIER_RUN_TS=job$SLURM_JOB_ID   # the same after a requeue, so the run resumes
torchrun --standalone --nproc_per_node=8 -m vernier.train vernier_det run_name=my_det
```

## Evaluate

```bash
python -m vernier.validate /scratch/runs/<run> val.rescore=final.pt val.n_samples=50000
```

The run's saved config names the data folder of the machine it was trained on; add `--data <folder>` when the store
is somewhere else:

```bash
python -m vernier.validate /scratch/runs/<run> --data /data/vernier-training_v1.1.zarr val.rescore=final.pt
```

### The paper's tables

The tables score all 50,000 draws of the test split. Vernier-Prob is two checkpoints scored as one ensemble of
32 + 32 members.

```bash
# Vernier-Det
torchrun --standalone --nproc_per_node=8 -m vernier.validate <det run> val.rescore=final.pt \
    eval_split=test val.n_samples=50000 val.rescore_tag=test

# Vernier-Prob: the HRRR-conditioned arm and the global arm
torchrun --standalone --nproc_per_node=8 -m vernier.validate <prob run A> val.rescore=final.pt \
    eval_split=test val.n_samples=50000 val.rescore_tag=test \
    val.crps_members=64 val.batch_size=640 val.struct_members=true \
    "val.rescore_ensemble=[final.pt,<prob run B>/final.pt]"
```

- **Splits.** The run's dataset decides the table: `spatio_temporal` is the main results table, `operational` the
  operational one.
- **Batch size.** `val.batch_size` must be a multiple of the member count.
- **Time.** On 8 H100 GPUs an ensemble takes about 40 minutes and a Vernier-Det rescore 4 minutes; on 8 A100 GPUs,
  about 65 and 7 minutes.
- **Result.** `<run>/rescore_test.json`. Its keys keep the `val` prefix on every split:

| Column | Key in the result file |
|---|---|
| MAE, bias | `val/<var>/phys/mae`, `val/<var>/phys/bias` with `<var>` = `wind_speed`, `t2m`, `td` |
| Direction MAE | `val_wind/dir/mae` |
| R_pair | `val/struct/<var>/r_sub` |
| Ensemble-mean MAE | `val_ens_mean/wind_speed_mean_members/mae`, `val_ens_mean/t2m/mae`, `val_ens_mean/td/mae`, `val_non_calm/ens_mean/dir/mae` |
| fCRPS | `val_ens/<var>/crps`, and `val_ens/dir/crps` |
| SSR | `val_ens/<var>/spread_skill` |
| Member R_pair | `val_ens_member/struct/<var>/r_sub_mean` (needs `val.struct_members=true`) |
