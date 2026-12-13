from __future__ import annotations

import json
import logging
import math
import os
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch import nn


ACTIONS = ("time", "temperature", "humidity", "bulletin")
TRIGGER_MODES = ("track_end", "interval_30s", "manual")
EVENT_TYPES = ("manual_play", "auto_play", "stop", "like", "dislike", "restart")
REWARDS = {
    "manual_play": 1.0,
    "auto_play": 0.5,
    "stop": -1.0,
    "like": 1.0,
    "dislike": -2.0,
    "restart": 0.5,
}
INPUT_SIZE = 14
MIN_TRAINING_SAMPLES = 30

logger = logging.getLogger(__name__)


def default_lab_dir() -> Path:
    cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache_root / "radio-voz" / "nn_lab"


def _finite(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} debe ser numérico") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} debe ser finito")
    return result


def _bounded_int(value: Any, name: str, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} debe ser entero") from error
    return min(maximum, max(minimum, parsed))


def _parse_timestamp(value: str | None = None) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError("timestamp_utc debe ser una fecha ISO-8601") from error
    if parsed.tzinfo is None:
        raise ValueError("timestamp_utc debe incluir zona horaria")
    return parsed.astimezone(timezone.utc)


class EventLogger:
    """Append-only JSONL event logger for the local laboratory dataset."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def log(
        self,
        event_type: str,
        action: str,
        *,
        trigger_mode: str,
        hour: int | None = None,
        minute: int | None = None,
        is_weekend: bool | None = None,
        songs_since_announcement: int = 0,
        rms_dbfs: float = -100.0,
        seconds_since_silence: float | None = None,
        recent_reward: float = 0.0,
        reward: float | None = None,
        timestamp_utc: str | None = None,
    ) -> dict[str, Any]:
        if event_type not in EVENT_TYPES:
            raise ValueError(f"event_type no válido: {event_type}")
        if action not in ACTIONS:
            raise ValueError(f"action no válida: {action}")
        if trigger_mode not in TRIGGER_MODES:
            raise ValueError(f"trigger_mode no válido: {trigger_mode}")
        moment = _parse_timestamp(timestamp_utc)
        local_moment = moment.astimezone()
        event = {
            "timestamp_utc": moment.isoformat().replace("+00:00", "Z"),
            "hour": local_moment.hour if hour is None else _bounded_int(hour, "hour", 0, 23),
            "minute": local_moment.minute if minute is None else _bounded_int(minute, "minute", 0, 59),
            "is_weekend": local_moment.weekday() >= 5 if is_weekend is None else bool(is_weekend),
            "songs_since_announcement": _bounded_int(
                songs_since_announcement, "songs_since_announcement", 0, 5
            ),
            "rms_dbfs": _finite(rms_dbfs, "rms_dbfs"),
            "seconds_since_silence": (
                None
                if seconds_since_silence is None
                else max(0.0, _finite(seconds_since_silence, "seconds_since_silence"))
            ),
            "trigger_mode": trigger_mode,
            "action": action,
            "event_type": event_type,
            "reward": _finite(REWARDS[event_type] if reward is None else reward, "reward"),
            "recent_reward": _finite(recent_reward, "recent_reward"),
        }
        self.write_event(event)
        return event

    def write_event(self, event: dict[str, Any]) -> None:
        validated = _validate_event(event)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(validated, ensure_ascii=False, allow_nan=False) + "\n")


def _validate_event(event: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(event, dict):
        raise ValueError("Cada evento debe ser un objeto JSON")
    required = (
        "timestamp_utc",
        "hour",
        "minute",
        "is_weekend",
        "songs_since_announcement",
        "rms_dbfs",
        "seconds_since_silence",
        "trigger_mode",
        "action",
        "event_type",
        "reward",
    )
    if any(key not in event for key in required):
        raise ValueError("Faltan campos requeridos en el evento")
    moment = _parse_timestamp(event["timestamp_utc"])
    event_type = event["event_type"]
    action = event["action"]
    trigger_mode = event["trigger_mode"]
    if event_type not in EVENT_TYPES or action not in ACTIONS or trigger_mode not in TRIGGER_MODES:
        raise ValueError("Evento contiene event_type, action o trigger_mode no válido")
    silence = event["seconds_since_silence"]
    if silence is not None:
        silence = max(0.0, _finite(silence, "seconds_since_silence"))
    return {
        "timestamp_utc": moment.isoformat().replace("+00:00", "Z"),
        "hour": _bounded_int(event["hour"], "hour", 0, 23),
        "minute": _bounded_int(event["minute"], "minute", 0, 59),
        "is_weekend": bool(event["is_weekend"]),
        "songs_since_announcement": _bounded_int(
            event["songs_since_announcement"], "songs_since_announcement", 0, 5
        ),
        "rms_dbfs": _finite(event["rms_dbfs"], "rms_dbfs"),
        "seconds_since_silence": silence,
        "trigger_mode": trigger_mode,
        "action": action,
        "event_type": event_type,
        "reward": _finite(event["reward"], "reward"),
        "recent_reward": _finite(event.get("recent_reward", 0.0), "recent_reward"),
    }


def read_events(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with Path(path).open("rb") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                events.append(_validate_event(json.loads(line)))
            except (
                json.JSONDecodeError,
                UnicodeDecodeError,
                TypeError,
                ValueError,
                OverflowError,
            ) as error:
                logger.warning("Se ignora línea inválida %s de %s: %s", line_number, path, error)
    return events


def encode_event(event: dict[str, Any]) -> np.ndarray:
    event = _validate_event(event)
    hour_angle = 2.0 * math.pi * event["hour"] / 24.0
    silence = event["seconds_since_silence"]
    features = [
        math.sin(hour_angle),
        math.cos(hour_angle),
        float(event["is_weekend"]),
        event["songs_since_announcement"] / 5.0,
        min(1.0, max(0.0, (event["rms_dbfs"] + 100.0) / 100.0)),
        0.0 if silence is None else min(1.0, silence / 300.0),
        min(1.0, max(-1.0, event["recent_reward"] / 2.0)),
        *[float(event["action"] == candidate) for candidate in ACTIONS],
        *[float(event["trigger_mode"] == candidate) for candidate in TRIGGER_MODES],
    ]
    return np.asarray(features, dtype=np.float32)


class RewardMLP(nn.Module):
    def __init__(self, input_size: int = INPUT_SIZE) -> None:
        super().__init__()
        self.input_size = input_size
        self.training_steps = 0
        self.network = nn.Sequential(
            nn.Linear(input_size, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] != self.input_size:
            raise ValueError(
                f"Se esperaba un tensor [batch, {self.input_size}], recibido {tuple(features.shape)}"
            )
        return self.network(features)

    def get_live_snapshot(
        self,
        features: np.ndarray | None = None,
        *,
        loss_history: Iterable[float] = (),
        event: dict[str, Any] | None = None,
        safe_actions: Iterable[str] = ACTIONS,
    ) -> dict[str, Any]:
        if self.training_steps < 1:
            return empty_live_snapshot()
        try:
            feature_array = (
                np.zeros(self.input_size, dtype=np.float32)
                if features is None
                else np.asarray(features, dtype=np.float32)
            )
            if feature_array.shape != (self.input_size,) or not np.isfinite(feature_array).all():
                return empty_live_snapshot()
            losses = [float(loss) for loss in loss_history]
            if not all(math.isfinite(loss) for loss in losses):
                return empty_live_snapshot()

            activations: list[np.ndarray] = [feature_array.copy()]
            weights: list[np.ndarray] = []
            tensor = torch.from_numpy(feature_array.copy()).reshape(1, -1)
            with torch.no_grad():
                for index, layer in enumerate(self.network):
                    tensor = layer(tensor)
                    if isinstance(layer, nn.Linear):
                        weight = layer.weight.detach().cpu().numpy().copy()
                        if not np.isfinite(weight).all():
                            return empty_live_snapshot()
                        scale = max(float(np.max(np.abs(weight))), 1e-8)
                        weights.append((weight / scale).astype(np.float32, copy=True))
                    if isinstance(layer, nn.ReLU) or index == len(self.network) - 1:
                        activation = tensor.detach().cpu().numpy().reshape(-1).copy()
                        if not np.isfinite(activation).all():
                            return empty_live_snapshot()
                        activations.append(activation)

                raw_scores: dict[str, float] = {}
                if event is not None:
                    for action in ACTIONS:
                        action_event = dict(event, action=action)
                        vector = torch.from_numpy(encode_event(action_event)).reshape(1, -1)
                        raw_scores[action] = float(self(vector).item())
            if not all(math.isfinite(score) for score in raw_scores.values()):
                return empty_live_snapshot()
            permitted = [action for action in safe_actions if action in ACTIONS]
            filtered_scores = {
                action: score if action in permitted else None
                for action, score in raw_scores.items()
            }
            return {
                "valid": True,
                "training_steps": self.training_steps,
                "activations": activations,
                "weights": weights,
                "loss_history": losses,
                "raw_scores": raw_scores,
                "filtered_scores": filtered_scores,
                "safe_actions": permitted,
                "event": {} if event is None else dict(event),
            }
        except (TypeError, ValueError, RuntimeError, OverflowError):
            return empty_live_snapshot()


def save_model(model: RewardMLP, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": 1,
            "input_size": model.input_size,
            "actions": list(ACTIONS),
            "training_steps": model.training_steps,
            "state_dict": model.state_dict(),
        },
        path,
    )


def load_model(path: Path) -> RewardMLP:
    try:
        checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    except (EOFError, IndexError, pickle.UnpicklingError) as error:
        raise ValueError(f"Checkpoint inválido: {error}") from error
    if not isinstance(checkpoint, dict):
        raise ValueError("El checkpoint debe ser un objeto")
    if checkpoint.get("version") != 1 or checkpoint.get("input_size") != INPUT_SIZE:
        raise ValueError("Versión o forma de modelo incompatible")
    if checkpoint.get("actions") != list(ACTIONS):
        raise ValueError("Orden de acciones incompatible")
    state_dict = checkpoint.get("state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError("Faltan los pesos del modelo")
    model = RewardMLP()
    model.load_state_dict(state_dict, strict=True)
    training_steps = checkpoint.get("training_steps", 0)
    if not isinstance(training_steps, int) or training_steps < 0:
        raise ValueError("Conteo de pasos de entrenamiento inválido")
    model.training_steps = training_steps
    model.eval()
    return model


def empty_live_snapshot() -> dict[str, Any]:
    return {
        "valid": False,
        "training_steps": 0,
        "activations": [],
        "weights": [],
        "loss_history": [],
        "raw_scores": {},
        "filtered_scores": {},
        "safe_actions": [],
        "event": {},
    }


def get_live_snapshot(
    model_or_path: RewardMLP | Path | None,
    features: np.ndarray | None = None,
    *,
    loss_history: Iterable[float] = (),
    event: dict[str, Any] | None = None,
    safe_actions: Iterable[str] = ACTIONS,
) -> dict[str, Any]:
    if model_or_path is None:
        return empty_live_snapshot()
    try:
        model = load_model(model_or_path) if isinstance(model_or_path, Path) else model_or_path
        return model.get_live_snapshot(
            features,
            loss_history=loss_history,
            event=event,
            safe_actions=safe_actions,
        )
    except (OSError, RuntimeError, ValueError):
        return empty_live_snapshot()


class SafetyRules:
    def __init__(self, max_per_hour: int = 2, cooldown_seconds: float = 300.0) -> None:
        self.max_per_hour = _bounded_int(max_per_hour, "max_per_hour", 1, 24)
        self.cooldown_seconds = max(0.0, _finite(cooldown_seconds, "cooldown_seconds"))

    def allowed(
        self,
        *,
        trigger_mode: str,
        is_playing: bool,
        launches_this_hour: int,
        seconds_since_last_launch: float | None,
    ) -> bool:
        if trigger_mode not in TRIGGER_MODES:
            raise ValueError(f"trigger_mode no válido: {trigger_mode}")
        if trigger_mode == "track_end" and is_playing:
            return False
        if launches_this_hour >= self.max_per_hour:
            return False
        if seconds_since_last_launch is not None:
            elapsed = _finite(seconds_since_last_launch, "seconds_since_last_launch")
            if elapsed < self.cooldown_seconds:
                return False
        return True

    def mask_actions(
        self,
        actions: Iterable[str],
        *,
        trigger_mode: str,
        is_playing: bool,
        launches_this_hour: int,
        seconds_since_last_launch: float | None,
    ) -> list[str]:
        if not self.allowed(
            trigger_mode=trigger_mode,
            is_playing=is_playing,
            launches_this_hour=launches_this_hour,
            seconds_since_last_launch=seconds_since_last_launch,
        ):
            return []
        return [action for action in actions if action in ACTIONS]


def recommend_action(
    model: RewardMLP | None,
    sample_count: int,
    context: dict[str, Any],
    safe_actions: Iterable[str],
    fallback_action: str = "time",
    min_samples: int = MIN_TRAINING_SAMPLES,
) -> str | None:
    candidates = [action for action in safe_actions if action in ACTIONS]
    if not candidates:
        return None
    if fallback_action in candidates and sample_count < min_samples:
        return fallback_action
    if model is None or sample_count < min_samples:
        return candidates[0]
    with torch.no_grad():
        scores = []
        for action in candidates:
            candidate_event = dict(context, action=action)
            scores.append(float(model(torch.from_numpy(encode_event(candidate_event))[None, :]).item()))
    return candidates[int(np.argmax(np.asarray(scores, dtype=np.float32)))]
