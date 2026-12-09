from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from uuid import uuid4


MIN_THRESHOLD_DBFS = -65.0
MAX_THRESHOLD_DBFS = -35.0
MIN_HOLD_SECONDS = 3.0
MAX_HOLD_SECONDS = 20.0
MIN_WAIT_SECONDS = 1.0
MAX_WAIT_SECONDS = 15.0
MIN_COOLDOWN_SECONDS = 30.0
MAX_COOLDOWN_SECONDS = 300.0


@dataclass(frozen=True)
class AdaptivePolicy:
    silence_threshold_dbfs: float
    wait_seconds: float
    cooldown_seconds: float
    hold_seconds: float = 2.0


class AdaptiveAI:
    """Small, deterministic contextual bandit with local JSON persistence."""

    def __init__(self, memory_path: Path, enabled: bool = False) -> None:
        self.memory_path = memory_path
        self.enabled = enabled
        self.load_warning = ""
        self._memory = self._default_memory()
        self._last_saved_at = time.monotonic()
        if memory_path.exists():
            try:
                loaded = json.loads(memory_path.read_text(encoding="utf-8"))
                self._memory = self._validate_memory(loaded)
            except (
                OSError,
                json.JSONDecodeError,
                TypeError,
                ValueError,
                KeyError,
                OverflowError,
            ) as error:
                self.load_warning = f"No se pudo cargar ai_memory.json: {error}"

    @staticmethod
    def _default_memory() -> dict:
        return {
            "version": 1,
            "noise_floor_dbfs": -58.0,
            "noise_samples": 0,
            "hold_adjustment_seconds": 0.0,
            "wait_adjustment_seconds": 0.0,
            "cooldown_adjustment_seconds": 0.0,
            "contexts": {},
        }

    @staticmethod
    def _validate_memory(payload: object) -> dict:
        if not isinstance(payload, dict) or payload.get("version") != 1:
            raise ValueError("versión de memoria incompatible")
        contexts = payload.get("contexts", {})
        if not isinstance(contexts, dict):
            raise ValueError("contextos de aprendizaje inválidos")
        memory = AdaptiveAI._default_memory()
        for key in (
            "noise_floor_dbfs",
            "noise_samples",
            "hold_adjustment_seconds",
            "wait_adjustment_seconds",
            "cooldown_adjustment_seconds",
        ):
            if key in payload:
                memory[key] = payload[key]
        for key, actions in contexts.items():
            if not isinstance(key, str) or not isinstance(actions, dict):
                raise ValueError("registro de contexto inválido")
            memory["contexts"][key] = {}
            for action, stats in actions.items():
                if not isinstance(action, str) or not isinstance(stats, dict):
                    raise ValueError("preferencia de acción inválida")
                wins = float(stats.get("wins", 0))
                losses = float(stats.get("losses", 0))
                if not math.isfinite(wins) or not math.isfinite(losses) or wins < 0 or losses < 0:
                    raise ValueError("conteo de aprendizaje inválido")
                memory["contexts"][key][action] = {"wins": wins, "losses": losses}
        memory["noise_floor_dbfs"] = _clamp(
            _finite_number(memory["noise_floor_dbfs"], "noise floor"),
            -75.0,
            -35.0,
        )
        memory["noise_samples"] = max(0, int(memory["noise_samples"]))
        memory["hold_adjustment_seconds"] = _clamp(
            _finite_number(memory["hold_adjustment_seconds"], "hold adjustment"),
            -3.0,
            5.0,
        )
        memory["wait_adjustment_seconds"] = _finite_number(
            memory["wait_adjustment_seconds"], "wait adjustment"
        )
        memory["wait_adjustment_seconds"] = _clamp(
            memory["wait_adjustment_seconds"], -5.0, 5.0
        )
        memory["cooldown_adjustment_seconds"] = _finite_number(
            memory["cooldown_adjustment_seconds"], "cooldown adjustment"
        )
        memory["cooldown_adjustment_seconds"] = _clamp(
            memory["cooldown_adjustment_seconds"], -30.0, 30.0
        )
        return memory

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled

    def policy(
        self,
        manual_threshold_dbfs: float,
        manual_wait_seconds: float,
        manual_cooldown_seconds: float,
        manual_hold_seconds: float = 2.0,
    ) -> AdaptivePolicy:
        if not self.enabled:
            return AdaptivePolicy(
                manual_threshold_dbfs,
                manual_wait_seconds,
                manual_cooldown_seconds,
                manual_hold_seconds,
            )
        floor = float(self._memory["noise_floor_dbfs"])
        threshold = _clamp(
            floor + 7.0, MIN_THRESHOLD_DBFS, MAX_THRESHOLD_DBFS
        )
        hold = _clamp(
            _clamp(manual_hold_seconds, MIN_HOLD_SECONDS, MAX_HOLD_SECONDS)
            + float(self._memory["hold_adjustment_seconds"]),
            MIN_HOLD_SECONDS,
            MAX_HOLD_SECONDS,
        )
        wait = _clamp(
            _clamp(manual_wait_seconds, MIN_WAIT_SECONDS, MAX_WAIT_SECONDS)
            + float(self._memory["wait_adjustment_seconds"]),
            MIN_WAIT_SECONDS,
            MAX_WAIT_SECONDS,
        )
        cooldown = _clamp(
            _clamp(
                manual_cooldown_seconds,
                MIN_COOLDOWN_SECONDS,
                MAX_COOLDOWN_SECONDS,
            )
            + float(self._memory["cooldown_adjustment_seconds"]),
            MIN_COOLDOWN_SECONDS,
            MAX_COOLDOWN_SECONDS,
        )
        return AdaptivePolicy(threshold, wait, cooldown, hold)

    def policy_reason(self) -> str:
        return (
            f"piso RMS {float(self._memory['noise_floor_dbfs']):.1f} dBFS "
            f"({int(self._memory['noise_samples'])} muestras); ajustes acumulados "
            f"hold {float(self._memory['hold_adjustment_seconds']):+.1f} s, "
            f"espera {float(self._memory['wait_adjustment_seconds']):+.1f} s y "
            f"cooldown {float(self._memory['cooldown_adjustment_seconds']):+.1f} s"
        )

    def observe_audio_level(self, dbfs: float, manual_threshold_dbfs: float) -> None:
        if not self.enabled or not math.isfinite(dbfs):
            return
        if dbfs <= -80.0 or dbfs > min(manual_threshold_dbfs - 3.0, -45.0):
            return
        old_floor = float(self._memory["noise_floor_dbfs"])
        self._memory["noise_floor_dbfs"] = _clamp(
            old_floor * 0.96 + dbfs * 0.04, -75.0, -35.0
        )
        self._memory["noise_samples"] = int(self._memory["noise_samples"]) + 1
        if time.monotonic() - self._last_saved_at >= 30:
            self.save()

    def record_action(
        self,
        action: str,
        hour: int,
        songs_since_announcement: int,
        *,
        restarted: bool = False,
        seconds_since_silence: float | None = None,
        automatic: bool = False,
    ) -> None:
        if not self.enabled:
            return
        context = self._context_key(hour, songs_since_announcement)
        actions = self._memory["contexts"].setdefault(context, {})
        stats = actions.setdefault(action, {"wins": 0.0, "losses": 0.0})
        stats["wins"] += (0.5 if automatic else 1.0) + (0.5 if restarted else 0.0)
        if seconds_since_silence is not None and seconds_since_silence >= 0:
            adjustment = -0.15 if seconds_since_silence <= 2.0 else (
                0.15 if seconds_since_silence >= 12.0 else 0.0
            )
            self._memory["wait_adjustment_seconds"] = _clamp(
                float(self._memory["wait_adjustment_seconds"]) + adjustment,
                -5.0,
                5.0,
            )
        self.save()

    def record_stop(
        self, action: str | None, hour: int, songs_since_announcement: int
    ) -> None:
        if not self.enabled:
            return
        if action:
            context = self._context_key(hour, songs_since_announcement)
            actions = self._memory["contexts"].setdefault(context, {})
            stats = actions.setdefault(action, {"wins": 0.0, "losses": 0.0})
            stats["losses"] += 1.0
        self._memory["cooldown_adjustment_seconds"] = _clamp(
            float(self._memory["cooldown_adjustment_seconds"]) + 1.0,
            -30.0,
            30.0,
        )
        self._memory["hold_adjustment_seconds"] = _clamp(
            float(self._memory["hold_adjustment_seconds"]) + 0.5,
            -3.0,
            5.0,
        )
        self.save()

    def recommend_action(
        self,
        hour: int,
        minute: int,
        songs_since_announcement: int,
        actions: Iterable[str] = ("time", "temperature", "humidity", "bulletin"),
    ) -> str:
        available = tuple(dict.fromkeys(actions))
        if not available:
            raise ValueError("Se necesita al menos una acción para recomendar.")
        if minute == 0 and "time" in available:
            return "time"
        if songs_since_announcement >= 3 and "bulletin" in available:
            return "bulletin"
        context = self._memory["contexts"].get(
            self._context_key(hour, songs_since_announcement), {}
        )
        total = sum(
            float(stats.get("wins", 0)) + float(stats.get("losses", 0))
            for stats in context.values()
        )

        def score(action: str) -> tuple[float, int, str]:
            stats = context.get(action, {})
            wins = float(stats.get("wins", 0))
            losses = float(stats.get("losses", 0))
            trials = wins + losses
            mean_reward = (wins + 1.0) / (trials + 2.0)
            exploration = math.sqrt(math.log(total + 2.0) / (trials + 1.0))
            return mean_reward + 0.2 * exploration, -available.index(action), action

        return max(available, key=score)

    def reset(self) -> None:
        self._memory = self._default_memory()
        self.save()

    def save(self) -> None:
        self.memory_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.memory_path.with_name(
            f".{self.memory_path.name}.{uuid4().hex}.tmp"
        )
        try:
            temporary.write_text(
                json.dumps(self._memory, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            temporary.replace(self.memory_path)
        finally:
            temporary.unlink(missing_ok=True)
        self._last_saved_at = time.monotonic()

    def _context_key(self, hour: int, songs_since_announcement: int) -> str:
        if not 0 <= hour <= 23:
            raise ValueError("La hora debe estar entre 0 y 23.")
        daypart = hour // 6
        song_bucket = min(5, max(0, songs_since_announcement))
        return f"{daypart}:{song_bucket}"


def _finite_number(value: object, label: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} debe ser finito")
    return number


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return min(maximum, max(minimum, value))
