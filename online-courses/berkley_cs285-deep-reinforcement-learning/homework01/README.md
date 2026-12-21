# CS285 Homework 1: Imitation Learning

This is a local setup for Berkeley CS285 Homework 1. See [the assignment handout](assignment.pdf) for the Push-T task, the MSE and flow-matching objectives, and the report requirements. The code runs on a laptop CPU and automatically uses CUDA if PyTorch detects it. The course's online grading and submission instructions are specific to enrolled students.

## Set up on Windows

Install Python 3.11 or 3.12, then run these PowerShell commands from this folder. Use a fresh virtual environment if you already have one from the course setup.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m hw1_imitation.train --help
```

If you installed Python 3.12, use `py -3.12` on the first line. On macOS or Linux, create the environment with `python3.11 -m venv .venv` and use `.venv/bin/python` for the other commands. Package installation and the first dataset download require internet access.

## Work through the assignment

1. Implement `MSEPolicy` in `src/hw1_imitation/model.py` and the training loop in `src/hw1_imitation/train.py`.
2. Log scalar training metrics with `logger.log({"train/loss": loss.item()}, step=step)`. Call `evaluate_policy` periodically from your training loop and switch back to training mode with `model.train()` afterward.
3. Implement `FlowMatchingPolicy` in `src/hw1_imitation/model.py` and reuse the training loop.

The starter entry point sets up the dataset, model, and run directory. Optimization and periodic evaluation begin once you implement the training loop.

```powershell
.\.venv\Scripts\python.exe -m hw1_imitation.train --policy-type mse --exp-name mse
.\.venv\Scripts\python.exe -m hw1_imitation.train --policy-type flow --exp-name flow
```

The first run downloads and extracts Push-T into `data/`. Later runs reuse the extracted dataset. Use `--data-dir` to point to a different cache. For a short run after implementing the loop, try `--num-epochs 1` and set `--eval-interval` low enough to trigger evaluation. Use `--num-video-episodes 0` to skip video recording.

## Local results

Each run writes to a new directory under `exp/`.

| File | Contents |
| --- | --- |
| `config.json` | Run settings, including the policy architecture and random seed |
| `log.csv` | One row per metric with columns `step,metric,value`. Filter by `train/loss` or `eval/mean_reward` to plot curves. |
| `videos/step_<step>_ep<episode>.mp4` | Recorded Push-T rollouts |
| `checkpoints/checkpoint_step_<step>.pt` | Model weights and normalization tensors. Rebuild the policy using the run configuration and the dimensions of the normalization tensors. |

Evaluation reports the mean of the peak reward from each of 100 seeded episodes. Use the CSV and videos for the assignment's plots and qualitative comparisons.
