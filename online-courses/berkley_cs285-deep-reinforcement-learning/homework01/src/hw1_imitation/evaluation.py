"""Evaluation utilities for Push-T policies."""

from __future__ import annotations

import csv
from contextlib import closing
from pathlib import Path

import gym_pusht  # noqa: F401
import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image

from hw1_imitation.data import Normalizer
from hw1_imitation.model import BasePolicy

ENV_ID = "gym_pusht/PushT-v0"
NUM_EVAL_EPISODES = 100


class Logger:
    """Append scalar metrics to a local CSV, one row per metric and step."""

    def __init__(self, path: Path):
        path.mkdir(parents=True)
        self.path = path
        self.csv_path = path / "log.csv"
        with self.csv_path.open("w", encoding="utf-8", newline="") as file:
            csv.writer(file).writerow(("step", "metric", "value"))

    def log(self, row: dict[str, float], step: int) -> None:
        with self.csv_path.open("a", encoding="utf-8", newline="") as file:
            csv.writer(file).writerows(
                (step, metric, value) for metric, value in row.items()
            )


def resize_frame(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    image = Image.fromarray(frame)
    resized = image.resize(size, resample=Image.BILINEAR)
    return np.asarray(resized)


def save_video(frames: list[np.ndarray], path: Path, fps: int = 20) -> None:
    if not frames:
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(
        path, fps=fps, codec="libx264", macro_block_size=1
    ) as writer:
        for frame in frames:
            writer.append_data(frame)


def evaluate_policy(
    model: BasePolicy,
    normalizer: Normalizer,
    device: torch.device,
    chunk_size: int,
    video_size: tuple[int, int],
    num_video_episodes: int,
    flow_num_steps: int,
    step: int,
    logger: Logger,
) -> None:
    """Run seeded Push-T rollouts and save their mean peak reward locally.

    Query the policy once per action chunk. Record the first
    ``num_video_episodes`` rollouts and save a checkpoint at this step.
    """
    model.eval()
    rewards: list[float] = []
    render_mode = "rgb_array" if num_video_episodes > 0 else None
    with closing(gym.make(ENV_ID, obs_type="state", render_mode=render_mode)) as env:
        action_low = env.action_space.low
        action_high = env.action_space.high

        for ep_idx in range(NUM_EVAL_EPISODES):
            obs, _ = env.reset(seed=ep_idx)
            done = False
            chunk_index = chunk_size
            action_chunk: np.ndarray | None = None
            frames: list[np.ndarray] = []
            max_reward = 0.0
            record_video = ep_idx < num_video_episodes

            while not done:
                if action_chunk is None or chunk_index >= chunk_size:
                    state = (
                        torch.from_numpy(normalizer.normalize_state(obs))
                        .float()
                        .to(device)
                    )
                    with torch.no_grad():
                        pred_chunk = (
                            model.sample_actions(
                                state.unsqueeze(0), num_steps=flow_num_steps
                            )
                            .cpu()
                            .numpy()[0]
                        )
                    action_chunk = normalizer.denormalize_action(pred_chunk)
                    action_chunk = np.clip(action_chunk, action_low, action_high)
                    chunk_index = 0

                action = action_chunk[chunk_index]
                obs, reward, terminated, truncated, _ = env.step(
                    action.astype(np.float32)
                )
                if record_video:
                    frame = env.render()
                    frame = resize_frame(frame, video_size)
                    frames.append(frame)
                max_reward = max(max_reward, float(reward))
                done = terminated or truncated
                chunk_index += 1

            rewards.append(max_reward)
            if record_video:
                save_video(
                    frames, logger.path / "videos" / f"step_{step}_ep{ep_idx}.mp4"
                )

    checkpoint_dir = logger.path / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "normalizer": {
                "state_mean": torch.from_numpy(normalizer.state_mean),
                "state_std": torch.from_numpy(normalizer.state_std),
                "action_mean": torch.from_numpy(normalizer.action_mean),
                "action_std": torch.from_numpy(normalizer.action_std),
            },
        },
        checkpoint_dir / f"checkpoint_step_{step}.pt",
    )
    logger.log({"eval/mean_reward": float(np.mean(rewards))}, step=step)
