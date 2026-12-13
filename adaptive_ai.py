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
            "manual_preferences": {
                "samples": 0,
                "silence_threshold_dbfs": -48.0,
                "silence_hold_seconds": 2.0,
                "silence_wait_seconds": 1.0,
                "auto_cooldown_seconds": 30.0,
            },
            "last_time_announcement_at": 0.0,
            "last_action": "",
            "last_action_at": 0.0,
            "action_times": {},
            "hourly_counts": {},
            "daily_summary": {},
            "disliked_actions": {},
            "liked_actions": {},
            "daypart_preferences": {},
            "conservative_mode": False,
            "max_locutions_per_hour": 2,
            "minimum_spacing_minutes": 5,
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
        memory["last_time_announcement_at"] = max(
            0.0,
            _finite_number(
                payload.get("last_time_announcement_at", 0.0),
                "última locución horaria",
            ),
        )
        memory["last_action"] = str(payload.get("last_action", ""))
        memory["last_action_at"] = max(
            0.0,
            _finite_number(payload.get("last_action_at", 0.0), "última acción"),
        )
        memory["conservative_mode"] = bool(payload.get("conservative_mode", False))
        memory["max_locutions_per_hour"] = min(
            5,
            max(1, int(payload.get("max_locutions_per_hour", 2))),
        )
        memory["minimum_spacing_minutes"] = min(
            60,
            max(1, int(payload.get("minimum_spacing_minutes", 5))),
        )
        for key in (
            "action_times",
            "hourly_counts",
            "daily_summary",
            "disliked_actions",
            "liked_actions",
            "daypart_preferences",
        ):
            value = payload.get(key, {})
            if not isinstance(value, dict):
                raise ValueError(f"datos inválidos: {key}")
            memory[key] = value
        if "manual_preferences" in payload:
            preferences = payload["manual_preferences"]
            if not isinstance(preferences, dict):
                raise ValueError("preferencias manuales inválidas")
            defaults = memory["manual_preferences"]
            defaults["samples"] = max(
                0,
                int(preferences.get("samples", 0)),
            )
            defaults["silence_threshold_dbfs"] = _clamp(
                _finite_number(
                    preferences.get(
                        "silence_threshold_dbfs",
                        defaults["silence_threshold_dbfs"],
                    ),
                    "umbral manual",
                ),
                MIN_THRESHOLD_DBFS,
                MAX_THRESHOLD_DBFS,
            )
            defaults["silence_hold_seconds"] = _clamp(
                _finite_number(
                    preferences.get(
                        "silence_hold_seconds",
                        defaults["silence_hold_seconds"],
                    ),
                    "hold manual",
                ),
                MIN_HOLD_SECONDS,
                MAX_HOLD_SECONDS,
            )
            defaults["silence_wait_seconds"] = _clamp(
                _finite_number(
                    preferences.get(
                        "silence_wait_seconds",
                        defaults["silence_wait_seconds"],
                    ),
                    "espera manual",
                ),
                MIN_WAIT_SECONDS,
                MAX_WAIT_SECONDS,
            )
            defaults["auto_cooldown_seconds"] = _clamp(
                _finite_number(
                    preferences.get(
                        "auto_cooldown_seconds",
                        defaults["auto_cooldown_seconds"],
                    ),
                    "cooldown manual",
                ),
                MIN_COOLDOWN_SECONDS,
                MAX_COOLDOWN_SECONDS,
            )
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

    def configure_scheduling(
        self,
        max_locutions_per_hour: int,
        minimum_spacing_minutes: int,
        conservative_mode: bool,
    ) -> None:
        self._memory["max_locutions_per_hour"] = min(
            5,
            max(1, int(max_locutions_per_hour)),
        )
        self._memory["minimum_spacing_minutes"] = min(
            60,
            max(1, int(minimum_spacing_minutes)),
        )
        self._memory["conservative_mode"] = bool(conservative_mode)
        if self.enabled:
            self.save()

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

    def manual_preferences_reason(self) -> str:
        preferences = self._memory["manual_preferences"]
        return (
            f"{int(preferences['samples'])} preferencias manuales guardadas; "
            f"umbral {float(preferences['silence_threshold_dbfs']):.1f} dBFS, "
            f"hold {float(preferences['silence_hold_seconds']):.1f} s, "
            f"espera {float(preferences['silence_wait_seconds']):.1f} s y "
            f"cooldown {float(preferences['auto_cooldown_seconds']):.0f} s"
        )

    def record_manual_preferences(
        self,
        silence_threshold_dbfs: float,
        silence_hold_seconds: float,
        silence_wait_seconds: float,
        auto_cooldown_seconds: float,
    ) -> None:
        if not self.enabled:
            return
        preferences = self._memory["manual_preferences"]
        samples = int(preferences["samples"]) + 1
        weight = 1.0 / samples

        def average(current: float, value: float) -> float:
            return float(current) * (1.0 - weight) + float(value) * weight

        preferences["samples"] = samples
        preferences["silence_threshold_dbfs"] = _clamp(
            average(
                preferences["silence_threshold_dbfs"],
                silence_threshold_dbfs,
            ),
            MIN_THRESHOLD_DBFS,
            MAX_THRESHOLD_DBFS,
        )
        preferences["silence_hold_seconds"] = _clamp(
            average(
                preferences["silence_hold_seconds"],
                silence_hold_seconds,
            ),
            MIN_HOLD_SECONDS,
            MAX_HOLD_SECONDS,
        )
        preferences["silence_wait_seconds"] = _clamp(
            average(
                preferences["silence_wait_seconds"],
                silence_wait_seconds,
            ),
            MIN_WAIT_SECONDS,
            MAX_WAIT_SECONDS,
        )
        preferences["auto_cooldown_seconds"] = _clamp(
            average(
                preferences["auto_cooldown_seconds"],
                auto_cooldown_seconds,
            ),
            MIN_COOLDOWN_SECONDS,
            MAX_COOLDOWN_SECONDS,
        )
        self.save()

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
        daypart = self._daypart(hour)
        preferred = self._memory["daypart_preferences"].setdefault(
            daypart,
            {},
        )
        preferred[action] = float(preferred.get(action, 0.0)) + 1.0
        if action in ("time", "bulletin"):
            self._memory["last_time_announcement_at"] = time.time()
        now = time.time()
        if action not in ("jingle1", "jingle2"):
            self._memory["last_action"] = action
            self._memory["last_action_at"] = now
            action_times = self._memory["action_times"]
            action_times[action] = now
            hour_key = time.strftime("%Y-%m-%d %H")
            hourly = self._memory["hourly_counts"]
            hourly[hour_key] = {
                **hourly.get(hour_key, {}),
                action: int(hourly.get(hour_key, {}).get(action, 0)) + 1,
            }
            day_key = time.strftime("%Y-%m-%d")
            daily = self._memory["daily_summary"]
            day = daily.setdefault(
                day_key,
                {"time": 0, "temperature": 0, "humidity": 0, "bulletin": 0,
                 "stop": 0},
            )
            if action in day:
                day[action] = int(day[action]) + 1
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
        day_key = time.strftime("%Y-%m-%d")
        day = self._memory["daily_summary"].setdefault(
            day_key,
            {"time": 0, "temperature": 0, "humidity": 0, "bulletin": 0,
             "stop": 0},
        )
        day["stop"] = int(day["stop"]) + 1
        self.save()

    def record_dislike(
        self,
        action: str,
        hour: int,
        songs_since_announcement: int,
    ) -> None:
        if not self.enabled:
            return
        context = self._context_key(hour, songs_since_announcement)
        actions = self._memory["contexts"].setdefault(context, {})
        stats = actions.setdefault(action, {"wins": 0.0, "losses": 0.0})
        stats["losses"] += 2.0
        dislikes = self._memory["disliked_actions"]
        dislikes[action] = float(dislikes.get(action, 0.0)) + 1.0
        self.save()

    def record_like(
        self,
        action: str,
        hour: int,
        songs_since_announcement: int,
    ) -> None:
        if not self.enabled:
            return
        context = self._context_key(hour, songs_since_announcement)
        actions = self._memory["contexts"].setdefault(context, {})
        stats = actions.setdefault(action, {"wins": 0.0, "losses": 0.0})
        stats["wins"] += 1.0
        likes = self._memory["liked_actions"]
        likes[action] = float(likes.get(action, 0.0)) + 1.0
        daypart = self._daypart(hour)
        preferred = self._memory["daypart_preferences"].setdefault(daypart, {})
        preferred[action] = float(preferred.get(action, 0.0)) + 1.0
        self.save()

    def daily_summary(self) -> str:
        day_key = time.strftime("%Y-%m-%d")
        day = self._memory["daily_summary"].get(
            day_key,
            {"time": 0, "temperature": 0, "humidity": 0, "bulletin": 0,
             "stop": 0},
        )
        return (
            f"Hoy: hora {day['time']}, temperatura {day['temperature']}, "
            f"humedad {day['humidity']}, boletín {day['bulletin']}; "
            f"interrupciones {day['stop']}."
        )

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
        now = time.time()
        spacing_seconds = int(self._memory["minimum_spacing_minutes"]) * 60
        elapsed_last = (
            now - float(self._memory["last_action_at"])
            if float(self._memory["last_action_at"]) > 0
            else float("inf")
        )
        elapsed_minutes = (
            (now - float(self._memory["last_time_announcement_at"])) / 60.0
            if float(self._memory["last_time_announcement_at"]) > 0
            else float("inf")
        )
        time_allowed = "time" in available and elapsed_minutes >= 55.0
        if time_allowed and minute == 0:
            return "time"
        if elapsed_last < spacing_seconds:
            available = tuple(
                action for action in available
                if action != str(self._memory["last_action"])
            )
        hour_key = time.strftime("%Y-%m-%d %H")
        hourly = self._memory["hourly_counts"].get(hour_key, {})
        hourly_total = sum(int(count) for count in hourly.values())
        if hourly_total >= int(self._memory["max_locutions_per_hour"]):
            available = tuple(
                action for action in available
                if action not in ("time", "temperature", "humidity", "bulletin")
            )
        if not available:
            return "temperature"
        if "time" in available and elapsed_minutes < 55.0:
            available = tuple(action for action in available if action != "time")
            if not available:
                raise ValueError("No hay acciones disponibles para recomendar.")
        if songs_since_announcement >= 3 and "bulletin" in available:
            return "bulletin"
        if time_allowed and elapsed_minutes >= 180.0:
            return "time"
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
            if self._memory["conservative_mode"] and trials < 3.0:
                mean_reward -= 0.35
            if action == str(self._memory["last_action"]):
                mean_reward -= 0.25
            dislike_count = float(
                self._memory["disliked_actions"].get(action, 0.0)
            )
            mean_reward -= min(0.5, dislike_count * 0.15)
            like_count = float(self._memory["liked_actions"].get(action, 0.0))
            mean_reward += min(0.5, like_count * 0.15)
            preferred = self._memory["daypart_preferences"].get(
                self._daypart(hour),
                {},
            )
            preferred_count = float(preferred.get(action, 0.0))
            preferred_total = sum(float(value) for value in preferred.values())
            if preferred_total:
                mean_reward += 0.15 * preferred_count / preferred_total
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

    @staticmethod
    def _daypart(hour: int) -> str:
        if 5 <= hour < 12:
            base = "morning"
        elif 12 <= hour < 18:
            base = "afternoon"
        elif 18 <= hour < 22:
            base = "evening"
        else:
            base = "night"
        return (
            f"weekend-{base}"
            if time.localtime().tm_wday >= 5
            else base
        )


def _finite_number(value: object, label: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} debe ser finito")
    return number


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return min(maximum, max(minimum, value))
