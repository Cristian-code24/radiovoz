from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import torch
from torch import nn

from nn_bandit import (
    RewardMLP,
    default_lab_dir,
    encode_event,
    load_model,
    read_events,
    save_model,
)
from nn_dashboard import plot_stats_dashboard


def train(
    events_path: Path,
    model_path: Path,
    *,
    epochs: int = 100,
    incremental: bool = False,
    snapshot_callback: Callable[[dict[str, Any]], None] | None = None,
    snapshot_safe_actions: Iterable[str] = ("time", "temperature", "humidity", "bulletin"),
) -> dict[str, float | int | list[float]]:
    if epochs < 1:
        raise ValueError("epochs debe ser mayor que cero")
    events = read_events(events_path)
    if not events:
        raise ValueError("No hay eventos válidos para entrenar")

    features = np.stack([encode_event(event) for event in events])
    targets = np.asarray([event["reward"] for event in events], dtype=np.float32).reshape(-1, 1)
    if not np.isfinite(features).all() or not np.isfinite(targets).all():
        raise ValueError("El dataset contiene valores no finitos")
    inputs = torch.from_numpy(features)
    labels = torch.from_numpy(targets)
    model = load_model(model_path) if incremental and Path(model_path).exists() else RewardMLP()
    model.train()
    loss_function = nn.SmoothL1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)

    with torch.no_grad():
        initial_loss = float(loss_function(model(inputs), labels).item())
    loss_history: list[float] = []
    for _ in range(epochs):
        optimizer.zero_grad()
        predictions = model(inputs)
        loss = loss_function(predictions, labels)
        if not torch.isfinite(loss):
            raise ValueError("La pérdida de entrenamiento no es finita")
        loss_history.append(float(loss.item()))
        loss.backward()
        optimizer.step()
        model.training_steps += 1
        if snapshot_callback is not None:
            snapshot_callback(
                model.get_live_snapshot(
                    features[0],
                    loss_history=loss_history,
                    event=events[-1],
                    safe_actions=snapshot_safe_actions,
                )
            )

    model.eval()
    with torch.no_grad():
        final_loss = float(loss_function(model(inputs), labels).item())
    if not np.isfinite((initial_loss, final_loss)).all():
        raise ValueError("Las métricas de entrenamiento no son finitas")
    save_model(model, model_path)
    metrics: dict[str, float | int | list[float]] = {
        "samples": len(events),
        "epochs": epochs,
        "loss_initial": initial_loss,
        "loss_final": final_loss,
        "loss_history": loss_history,
    }
    metrics_path = Path(model_path).with_name("train_metrics.json")
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    plot_stats_dashboard(
        events_path,
        loss_history,
        Path(model_path).parent / "nn_dashboard",
    )
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Entrenamiento local del MLP de Radio Voz")
    parser.add_argument("--events", type=Path, default=default_lab_dir() / "events.jsonl")
    parser.add_argument("--model", type=Path, default=default_lab_dir() / "nn_bandit.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--incremental", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    metrics = train(args.events, args.model, epochs=args.epochs, incremental=args.incremental)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
