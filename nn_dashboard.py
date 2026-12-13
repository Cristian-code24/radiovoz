from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from nn_bandit import ACTIONS, read_events


def load_events(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return read_events(path)


def plot_training_loss(loss_history: list[float], out_path: Path) -> None:
    if not loss_history:
        return
    losses = [float(loss) for loss in loss_history]
    if not all(math.isfinite(loss) for loss in losses):
        raise ValueError("El historial de loss contiene valores no finitos")
    plt.figure(figsize=(7, 3.5))
    plt.plot(range(1, len(losses) + 1), losses, marker="o", linewidth=1.8)
    plt.title("Pérdida (loss) por época")
    plt.xlabel("Época")
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_stats_dashboard(
    events_path: Path,
    loss_history: list[float],
    out_dir: Path,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_events(events_path)
    plot_training_loss(loss_history, out_dir / "loss_curve.png")
    if not rows:
        return

    means = []
    for action in ACTIONS:
        rewards = [row["reward"] for row in rows if row["action"] == action]
        means.append(float(np.mean(rewards)) if rewards else 0.0)

    plt.figure(figsize=(7, 3.5))
    plt.bar(ACTIONS, means)
    plt.axhline(0.0, linewidth=1)
    plt.title("Recompensa promedio por locución")
    plt.ylabel("Reward medio")
    plt.tight_layout()
    plt.savefig(out_dir / "reward_by_action.png", dpi=150)
    plt.close()

    matrix = np.zeros((len(ACTIONS), 24), dtype=float)
    for row in rows:
        matrix[ACTIONS.index(row["action"]), row["hour"]] += 1.0

    plt.figure(figsize=(9, 3.5))
    plt.imshow(matrix, aspect="auto")
    plt.yticks(range(len(ACTIONS)), ACTIONS)
    plt.xticks(range(0, 24, 2))
    plt.xlabel("Hora del día")
    plt.colorbar(label="Eventos")
    plt.title("Frecuencia de locuciones por hora")
    plt.tight_layout()
    plt.savefig(out_dir / "heatmap_hour_action.png", dpi=150)
    plt.close()

    rms_values = [row["rms_dbfs"] for row in rows]
    if rms_values:
        plt.figure(figsize=(8, 3.2))
        plt.plot(rms_values, linewidth=1.2)
        plt.title("Nivel RMS registrado en eventos (dBFS)")
        plt.xlabel("Evento #")
        plt.ylabel("dBFS")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir / "rms_series.png", dpi=150)
        plt.close()
