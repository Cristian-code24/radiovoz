from __future__ import annotations

import argparse
import json
import logging
import math
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from nn_bandit import (
    ACTIONS,
    EventLogger,
    SafetyRules,
    default_lab_dir,
    encode_event,
    get_live_snapshot as build_live_snapshot,
    load_model,
    read_events,
    recommend_action,
)
from train_nn import train


class LabDemo:
    def __init__(self, data_dir: Path, max_per_hour: int, cooldown: float) -> None:
        self.data_dir = data_dir
        self.events = EventLogger(data_dir / "events.jsonl")
        self.rules = SafetyRules(max_per_hour, cooldown)
        self.model = None
        self.samples = 0
        self.hourly_launches = 0
        self.launch_hour: int | None = None
        self.last_launch_monotonic: float | None = None
        self.last_context: dict | None = None
        self.feedback_marked = False
        self.recent_reward = 0.0
        self.loss_history: list[float] = []
        self.songs_since_announcement = 0
        self.music_playing = False
        self.voice_playing = False
        try:
            self.model = load_model(data_dir / "nn_bandit.pt")
        except (OSError, RuntimeError, ValueError) as error:
            print(f"Modelo local no disponible; se usa fallback: {error}")
        try:
            events = read_events(data_dir / "events.jsonl")
            self.samples = len(events)
            self._restore_recent_state(events)
        except OSError:
            self.samples = 0
        metrics_path = data_dir / "train_metrics.json"
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            if not isinstance(metrics, dict):
                raise ValueError("train_metrics.json debe ser un objeto")
            history = metrics.get("loss_history", [])
            if not isinstance(history, list):
                raise ValueError("loss_history debe ser una lista")
            parsed_history = [float(value) for value in history]
            if not all(math.isfinite(value) for value in parsed_history):
                raise ValueError("loss_history contiene valores no finitos")
            self.loss_history = parsed_history
        except FileNotFoundError:
            pass
        except (OSError, TypeError, ValueError) as error:
            logging.warning("No se pudo cargar el historial del modelo: %s", error)

    def _restore_recent_state(self, events: list[dict]) -> None:
        now = datetime.now().astimezone()
        launch_times: list[datetime] = []
        for event in events:
            event_type = event["event_type"]
            if event_type in ("manual_play", "auto_play"):
                moment = datetime.fromisoformat(
                    event["timestamp_utc"].replace("Z", "+00:00")
                ).astimezone()
                launch_times.append(moment)
                if moment.date() == now.date() and moment.hour == now.hour:
                    self.hourly_launches += 1
                self.last_context = event
                self.feedback_marked = False
                self.recent_reward = event["reward"]
            elif event_type in ("like", "dislike", "stop", "restart"):
                if self.last_context is not None:
                    self.last_context = event
                if event_type in ("like", "dislike"):
                    self.feedback_marked = True
                self.recent_reward = event["reward"]

        self.launch_hour = now.hour
        if launch_times:
            elapsed = max(0.0, (now - max(launch_times)).total_seconds())
            self.last_launch_monotonic = time.monotonic() - elapsed

    def _context(self, action: str) -> dict:
        now = datetime.now().astimezone()
        return {
            "timestamp_utc": now.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
            "hour": now.hour,
            "minute": now.minute,
            "is_weekend": now.weekday() >= 5,
            "songs_since_announcement": self.songs_since_announcement,
            "rms_dbfs": -100.0,
            "seconds_since_silence": None,
            "recent_reward": self.recent_reward,
            "trigger_mode": "manual",
            "action": action,
            "event_type": "manual_play",
            "reward": 1.0,
        }

    def launch(self, action: str | None, trigger_mode: str) -> bool:
        if action is not None and action not in ACTIONS:
            print(f"Acción desconocida: {action}")
            return False
        if trigger_mode == "track_end":
            self.songs_since_announcement = min(5, self.songs_since_announcement + 1)
        now = datetime.now().astimezone()
        if self.launch_hour != now.hour:
            self.launch_hour = now.hour
            self.hourly_launches = 0
        elapsed = (
            None
            if self.last_launch_monotonic is None
            else time.monotonic() - self.last_launch_monotonic
        )
        safe_actions = self.rules.mask_actions(
            ACTIONS,
            trigger_mode=trigger_mode,
            is_playing=self.music_playing or self.voice_playing,
            launches_this_hour=self.hourly_launches,
            seconds_since_last_launch=elapsed,
        )
        if not safe_actions:
            print("Bloqueado por las reglas de seguridad (hora, cooldown o reproducción).")
            return False

        context = self._context(action or "time")
        context["trigger_mode"] = trigger_mode
        if action is not None and action not in safe_actions:
            print(f"Acción bloqueada por la máscara de seguridad: {action}")
            return False
        selected = action or recommend_action(
            self.model,
            self.samples,
            context,
            safe_actions,
            fallback_action="time",
        )
        if selected is None:
            print("No hay acciones permitidas.")
            return False
        context["action"] = selected
        context["trigger_mode"] = trigger_mode
        context["event_type"] = "manual_play" if trigger_mode == "manual" else "auto_play"
        context["reward"] = 1.0 if trigger_mode == "manual" else 0.5
        self.events.write_event(context)
        self.samples += 1
        self.hourly_launches += 1
        self.last_launch_monotonic = time.monotonic()
        self.last_context = context
        self.feedback_marked = False
        self.recent_reward = context["reward"]
        self.songs_since_announcement = 0
        self.voice_playing = True
        print(f"Locución simulada: {selected} ({trigger_mode})")
        return True

    def feedback(self, event_type: str) -> bool:
        if event_type not in ("like", "dislike", "stop", "restart"):
            raise ValueError(f"Tipo de feedback no válido: {event_type}")
        if self.last_context is None:
            print("Primero simula una locución para registrar feedback.")
            return False
        if event_type in ("like", "dislike") and self.feedback_marked:
            print("Esta locución ya fue valorada; no se repite la recompensa.")
            return False
        if event_type == "stop" and not self.voice_playing:
            print("No hay una locución simulada en curso para detener.")
            return False
        feedback = dict(self.last_context)
        now = datetime.now().astimezone()
        feedback["timestamp_utc"] = now.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        feedback["hour"] = now.hour
        feedback["minute"] = now.minute
        feedback["is_weekend"] = now.weekday() >= 5
        feedback["event_type"] = event_type
        feedback["reward"] = {"like": 1.0, "dislike": -2.0, "stop": -1.0, "restart": 0.5}[
            event_type
        ]
        if event_type == "stop":
            self.voice_playing = False
        elif event_type == "restart":
            self.voice_playing = True
        self.events.write_event(feedback)
        self.samples += 1
        if event_type in ("like", "dislike"):
            self.feedback_marked = True
        self.recent_reward = feedback["reward"]
        self.last_context = feedback
        print(f"Evento registrado: {event_type} ({feedback['reward']:+.1f})")
        return True

    def live_snapshot(self) -> dict:
        event = self.last_context or self._context("time")
        permitted = self.live_safe_actions()
        return build_live_snapshot(
            self.model,
            encode_event(event),
            loss_history=self.loss_history,
            event=event,
            safe_actions=permitted,
        )

    def live_safe_actions(self) -> list[str]:
        now = datetime.now().astimezone()
        launches = self.hourly_launches if self.launch_hour == now.hour else 0
        elapsed = (
            None
            if self.last_launch_monotonic is None
            else time.monotonic() - self.last_launch_monotonic
        )
        permitted = self.rules.mask_actions(
            ACTIONS,
            trigger_mode="track_end",
            is_playing=self.music_playing or self.voice_playing,
            launches_this_hour=launches,
            seconds_since_last_launch=elapsed,
        )
        return permitted

    def train_now(self) -> None:
        metrics = train(
            self.data_dir / "events.jsonl",
            self.data_dir / "nn_bandit.pt",
            incremental=False,
        )
        self.model = load_model(self.data_dir / "nn_bandit.pt")
        self.samples = metrics["samples"]
        self.loss_history = metrics["loss_history"]
        print(
            "Entrenamiento completado: "
            f"{metrics['samples']} muestras, loss {metrics['loss_initial']:.4f} "
            f"→ {metrics['loss_final']:.4f}"
        )

    def interval_loop(self, stop_event: threading.Event) -> None:
        while not stop_event.wait(30.0):
            self.launch(None, "interval_30s")


def run_gui(data_dir: Path, *, interval_30s: bool = False) -> int:
    from PySide6.QtWidgets import QApplication

    from session_stats import SessionStats
    from stats_panel import StatisticsDialog

    application = QApplication.instance() or QApplication([])
    stats = SessionStats(data_dir / "session_stats.jsonl")
    window = StatisticsDialog(
        stats.path,
        store=stats,
        lab_data_dir=data_dir,
        lab_interval_30s=interval_30s,
    )
    window.tabs.setCurrentWidget(window.lab_tab)
    window.resize(1100, 850)
    window.show()
    return application.exec()


def main() -> int:
    parser = argparse.ArgumentParser(description="Simulador local del laboratorio Radio Voz")
    parser.add_argument("--data-dir", type=Path, default=default_lab_dir())
    parser.add_argument("--max-per-hour", type=int, default=2)
    parser.add_argument("--cooldown", type=float, default=300.0)
    parser.add_argument("--gui", action="store_true", help="Abre el panel PySide6 del laboratorio")
    parser.add_argument(
        "--interval-30s",
        action="store_true",
        help="Activa el disparador de prueba cada 30 segundos (apagado por defecto)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    if args.gui:
        return run_gui(args.data_dir, interval_30s=args.interval_30s)
    demo = LabDemo(args.data_dir, args.max_per_hour, args.cooldown)
    stop_event = threading.Event()
    if args.interval_30s:
        threading.Thread(target=demo.interval_loop, args=(stop_event,), daemon=True).start()
        print("Disparador de laboratorio cada 30 s activo.")
    print(
        "Comandos: track_end, launch ACTION, playing on|off, finish, like, dislike, "
        "stop, restart, train, quit"
    )
    try:
        while True:
            command = input("lab> ").strip().lower().split()
            if not command:
                continue
            if command[0] in ("quit", "exit"):
                return 0
            if command[0] == "track_end":
                demo.launch(None, "track_end")
            elif command[0] == "launch" and len(command) == 2:
                demo.launch(command[1], "manual")
            elif command[0] == "playing" and len(command) == 2 and command[1] in ("on", "off"):
                demo.music_playing = command[1] == "on"
                print(f"Reproducción simulada: {command[1]}")
            elif command[0] == "finish":
                demo.voice_playing = False
                print("Locución simulada finalizada.")
            elif command[0] in ("like", "dislike", "stop", "restart"):
                demo.feedback(command[0])
            elif command[0] == "train":
                try:
                    demo.train_now()
                except (OSError, RuntimeError, ValueError) as error:
                    print(f"No se pudo entrenar el modelo: {error}")
            else:
                print("Comando no reconocido.")
    except (EOFError, KeyboardInterrupt):
        return 0
    finally:
        stop_event.set()


if __name__ == "__main__":
    raise SystemExit(main())
