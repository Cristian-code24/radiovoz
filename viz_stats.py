from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QObject, QThread, QTimer, Qt, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from demo_lab import LabDemo
from live_nn_view import LiveNNView
from nn_bandit import ACTIONS, load_model, read_events
from train_nn import train


logger = logging.getLogger(__name__)


class _TrainingWorker(QObject):
    snapshot_ready = Signal(object)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        events_path: Path,
        model_path: Path,
        safe_actions: list[str],
        capture_snapshots: bool,
    ) -> None:
        super().__init__()
        self.events_path = events_path
        self.model_path = model_path
        self.safe_actions = safe_actions
        self.capture_snapshots = capture_snapshots

    @Slot()
    def run(self) -> None:
        try:
            metrics = train(
                self.events_path,
                self.model_path,
                incremental=False,
                snapshot_callback=self.snapshot_ready.emit if self.capture_snapshots else None,
                snapshot_safe_actions=self.safe_actions,
            )
        except (OSError, RuntimeError, ValueError) as error:
            self.failed.emit(str(error))
        else:
            self.completed.emit(metrics)


class NeuralLabTab(QWidget):
    """Statistics tab that hosts the live network and local lab charts."""

    def __init__(
        self,
        data_dir: Path,
        *,
        interval_30s: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.data_dir = Path(data_dir)
        self.demo = LabDemo(self.data_dir, max_per_hour=2, cooldown=300.0)
        self._active = False
        self._training_thread: QThread | None = None
        self._training_worker: _TrainingWorker | None = None
        self._interval_enabled = interval_30s
        self._build_ui()
        self._live_timer = QTimer(self)
        self._live_timer.setInterval(280)
        self._live_timer.timeout.connect(self.refresh_live)
        self._interval_timer = QTimer(self)
        self._interval_timer.setInterval(30_000)
        self._interval_timer.timeout.connect(self.simulate_interval)
        self.refresh_charts()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        controls = QHBoxLayout()
        self.action_combo = QComboBox()
        self.action_combo.addItems(ACTIONS)
        self.launch_button = QPushButton("Lanzar acción")
        self.track_end_button = QPushButton("Fin de pista")
        self.like_button = QPushButton("Me gusta")
        self.dislike_button = QPushButton("No me gusta")
        self.train_button = QPushButton("Entrenar ahora")
        self.refresh_button = QPushButton("Refrescar gráficos")
        for control in (
            self.action_combo,
            self.launch_button,
            self.track_end_button,
            self.like_button,
            self.dislike_button,
            self.train_button,
            self.refresh_button,
        ):
            controls.addWidget(control)
        root.addLayout(controls)

        options = QHBoxLayout()
        self.music_playing = QCheckBox("Música simulada reproduciéndose")
        self.finish_button = QPushButton("Finalizar simulación")
        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        options.addWidget(self.music_playing)
        options.addWidget(self.finish_button)
        options.addWidget(self.status_label, 1)
        root.addLayout(options)

        content = QWidget()
        content_layout = QVBoxLayout(content)
        self.live_view = LiveNNView(content)
        content_layout.addWidget(self.live_view)
        self.figure = Figure(figsize=(10, 6), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumHeight(480)
        self.axes = self.figure.subplots(2, 2)
        content_layout.addWidget(self.canvas)
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        root.addWidget(scroll, 1)

        self.launch_button.clicked.connect(self.launch_manual)
        self.track_end_button.clicked.connect(self.simulate_track_end)
        self.like_button.clicked.connect(lambda: self.rate("like"))
        self.dislike_button.clicked.connect(lambda: self.rate("dislike"))
        self.train_button.clicked.connect(self.start_training)
        self.refresh_button.clicked.connect(self.refresh_charts)
        self.music_playing.toggled.connect(self.set_music_playing)
        self.finish_button.clicked.connect(self.finish_voice)

    def set_active(self, active: bool) -> None:
        self._active = active
        if active:
            self._live_timer.start()
            if self._interval_enabled:
                self._interval_timer.start()
            self.refresh_live()
        else:
            self._live_timer.stop()
            self._interval_timer.stop()

    @property
    def is_training(self) -> bool:
        return self._training_thread is not None and self._training_thread.isRunning()

    @Slot()
    def refresh_live(self) -> None:
        if not self._active or not self.isVisible():
            return
        if self._training_thread is not None and self._training_thread.isRunning():
            return
        try:
            self.live_view.set_snapshot(self.demo.live_snapshot())
        except (TypeError, ValueError, RuntimeError) as error:
            self.status_label.setText(f"No se pudo actualizar la red: {error}")

    @Slot(object)
    def receive_snapshot(self, snapshot: object) -> None:
        if not self._active or not isinstance(snapshot, dict):
            return
        try:
            self.live_view.set_snapshot(snapshot)
        except (TypeError, ValueError, RuntimeError) as error:
            self.status_label.setText(f"Snapshot de entrenamiento inválido: {error}")

    @Slot()
    def launch_manual(self) -> None:
        action = self.action_combo.currentText()
        started = self.demo.launch(action, "manual")
        self.status_label.setText(
            f"Locución simulada: {action}." if started else "Lanzamiento bloqueado por reglas."
        )
        self.refresh_after_event()

    @Slot()
    def simulate_track_end(self) -> None:
        started = self.demo.launch(None, "track_end")
        self.status_label.setText(
            "Acción simulada lanzada." if started else "Fin de pista bloqueado por reglas."
        )
        self.refresh_after_event()

    @Slot()
    def simulate_interval(self) -> None:
        started = self.demo.launch(None, "interval_30s")
        self.status_label.setText(
            "Intervalo simulado." if started else "Intervalo bloqueado por reglas."
        )
        self.refresh_after_event()

    @Slot(str)
    def rate(self, event_type: str) -> None:
        was_marked = self.demo.feedback_marked
        recorded = self.demo.feedback(event_type)
        if recorded:
            self.status_label.setText(f"Feedback registrado: {event_type}.")
        elif self.demo.last_context is None:
            self.status_label.setText("No hay una locución reciente que valorar.")
        elif event_type in ("like", "dislike") and was_marked:
            self.status_label.setText("Esta locución ya fue valorada; no se repitió.")
        else:
            self.status_label.setText("No hay una locución simulada en curso.")
        self.refresh_after_event()

    @Slot(bool)
    def set_music_playing(self, playing: bool) -> None:
        self.demo.music_playing = playing

    @Slot()
    def finish_voice(self) -> None:
        self.demo.voice_playing = False
        self.status_label.setText("Locución simulada finalizada.")
        self.refresh_live()

    def refresh_after_event(self) -> None:
        self.refresh_charts()
        self.refresh_live()

    @Slot()
    def refresh_charts(self) -> None:
        try:
            events = read_events(self.data_dir / "events.jsonl")
        except FileNotFoundError:
            events = []
        except OSError as error:
            self.status_label.setText(f"No se pudieron leer eventos.jsonl: {error}")
            events = []
        history = self._read_loss_history()
        axes = self.axes.flat
        for axis in axes:
            axis.clear()
            axis.set_facecolor("#111d25")
            axis.tick_params(colors="#c5d5dc")
            for spine in axis.spines.values():
                spine.set_color("#526773")

        loss_axis, reward_axis, heatmap_axis, rms_axis = self.axes.flat
        if history:
            loss_axis.plot(range(1, len(history) + 1), history, color="#54c9a9")
            loss_axis.set_title("Loss por época", color="#e8edf2")
            loss_axis.set_xlabel("Época", color="#c5d5dc")
            loss_axis.set_ylabel("Loss", color="#c5d5dc")
            loss_axis.grid(alpha=0.25)
        else:
            self._empty_axis(loss_axis, "Loss por época", "Sin historial de entrenamiento")

        if events:
            means = [
                float(np.mean([row["reward"] for row in events if row["action"] == action]))
                if any(row["action"] == action for row in events)
                else 0.0
                for action in ACTIONS
            ]
            reward_axis.bar(ACTIONS, means, color="#6ca9e8")
            reward_axis.axhline(0, color="#a8bbc6", linewidth=0.8)
            reward_axis.set_title("Recompensa promedio por locución", color="#e8edf2")
            reward_axis.tick_params(axis="x", rotation=18)

            matrix = np.zeros((len(ACTIONS), 24), dtype=float)
            for row in events:
                matrix[ACTIONS.index(row["action"]), row["hour"]] += 1
            heatmap_axis.imshow(matrix, aspect="auto", cmap="viridis")
            heatmap_axis.set_yticks(range(len(ACTIONS)), ACTIONS)
            heatmap_axis.set_xticks(range(0, 24, 2))
            heatmap_axis.set_title("Frecuencia por hora × acción", color="#e8edf2")
            heatmap_axis.set_xlabel("Hora", color="#c5d5dc")

            rms_axis.plot(
                range(1, len(events) + 1),
                [row["rms_dbfs"] for row in events],
                color="#e58f7a",
            )
            rms_axis.set_title("RMS de eventos (dBFS)", color="#e8edf2")
            rms_axis.set_xlabel("Evento", color="#c5d5dc")
            rms_axis.grid(alpha=0.25)
            self.status_label.setText(f"{len(events)} eventos locales cargados.")
        else:
            self._empty_axis(reward_axis, "Recompensa promedio por locución", "Sin eventos aún")
            self._empty_axis(heatmap_axis, "Frecuencia por hora × acción", "Sin eventos aún")
            self._empty_axis(rms_axis, "RMS de eventos (dBFS)", "Sin eventos aún")
            if not history:
                self.status_label.setText("Sin eventos ni entrenamiento; registra o simula una locución.")
            else:
                self.status_label.setText("Sin eventos todavía; se muestra el historial de loss.")
        self.figure.tight_layout()
        self.canvas.draw_idle()

    @staticmethod
    def _empty_axis(axis, title: str, message: str) -> None:
        axis.set_title(title, color="#e8edf2")
        axis.text(
            0.5,
            0.5,
            message,
            color="#a8bbc6",
            ha="center",
            va="center",
            transform=axis.transAxes,
        )
        axis.set_xticks([])
        axis.set_yticks([])

    def _read_loss_history(self) -> list[float]:
        path = self.data_dir / "train_metrics.json"
        try:
            metrics = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(metrics, dict):
                raise ValueError("train_metrics.json debe ser un objeto")
            if not isinstance(metrics, dict):
                raise ValueError("train_metrics.json debe ser un objeto")
            history = metrics.get("loss_history", [])
            if not isinstance(history, list):
                raise ValueError("loss_history debe ser una lista")
            values = [float(value) for value in history]
            if not all(math.isfinite(value) for value in values):
                raise ValueError("loss_history contiene valores no finitos")
            self.demo.loss_history = values
            return values
        except FileNotFoundError:
            return self.demo.loss_history
        except (OSError, TypeError, ValueError) as error:
            logger.warning("No se pudo leer train_metrics.json: %s", error)
            return self.demo.loss_history

    @Slot()
    def start_training(self) -> None:
        if self._training_thread is not None and self._training_thread.isRunning():
            return
        thread = QThread(self)
        worker = _TrainingWorker(
            self.data_dir / "events.jsonl",
            self.data_dir / "nn_bandit.pt",
            self.demo.live_safe_actions(),
            capture_snapshots=self._active,
        )
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.snapshot_ready.connect(self.receive_snapshot)
        worker.completed.connect(self.training_completed)
        worker.failed.connect(self.training_failed)
        worker.completed.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self.clear_training_refs)
        self._training_thread = thread
        self._training_worker = worker
        for button in (
            self.launch_button,
            self.track_end_button,
            self.like_button,
            self.dislike_button,
            self.train_button,
        ):
            button.setEnabled(False)
        self.status_label.setText("Entrenando en CPU…")
        thread.start()

    @Slot(object)
    def training_completed(self, metrics: object) -> None:
        if not isinstance(metrics, dict):
            self.training_failed("Respuesta de entrenamiento inválida.")
            return
        try:
            self.demo.model = load_model(self.data_dir / "nn_bandit.pt")
        except (OSError, RuntimeError, ValueError) as error:
            self.training_failed(str(error))
            return
        self.demo.samples = int(metrics["samples"])
        self.demo.loss_history = list(metrics["loss_history"])
        self.status_label.setText(
            f"Entrenamiento listo: {self.demo.samples} muestras, "
            f"loss final {metrics['loss_final']:.4f}."
        )
        self.refresh_charts()
        self.refresh_live()

    @Slot(str)
    def training_failed(self, message: str) -> None:
        self.status_label.setText(f"No se pudo entrenar: {message}")

    @Slot()
    def clear_training_refs(self) -> None:
        self._training_thread = None
        self._training_worker = None
        for button in (
            self.launch_button,
            self.track_end_button,
            self.like_button,
            self.dislike_button,
            self.train_button,
        ):
            button.setEnabled(True)
        if self._active and self._interval_enabled:
            self._interval_timer.start()
