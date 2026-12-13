from __future__ import annotations

import math
from typing import Any

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget

from nn_bandit import ACTIONS, empty_live_snapshot


class LiveNNView(QWidget):
    """Paint-only view of detached NumPy snapshots from the lab model."""

    _INPUT_LABELS = (
        "Hora · sen",
        "Hora · cos",
        "Fin de semana",
        "Canciones",
        "RMS dBFS",
        "Silencio s",
        "Reward reciente",
        "Acción · hora",
        "Acción · temp",
        "Acción · hum",
        "Acción · boletín",
        "Trigger · pista",
        "Trigger · 30 s",
        "Trigger · manual",
    )
    _VISIBLE_HIDDEN_NODES = 16

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(780, 560)
        self.snapshot = empty_live_snapshot()
        self._pulse_frame = 0
        self.setWindowTitle("Radio Voz | Red neuronal en vivo")

    def set_snapshot(self, snapshot: dict[str, Any]) -> None:
        if not isinstance(snapshot, dict):
            raise ValueError("El snapshot debe ser un diccionario")
        if not snapshot.get("valid", False):
            self.snapshot = empty_live_snapshot()
            self._pulse_frame += 1
            self.update()
            return

        activations = self._copy_arrays(snapshot.get("activations", ()), ndim=1)
        weights = self._copy_arrays(snapshot.get("weights", ()), ndim=2)
        if len(activations) != len(weights) + 1 or len(weights) < 1:
            raise ValueError("El snapshot contiene capas incompatibles")
        for index, matrix in enumerate(weights):
            if matrix.shape != (activations[index + 1].size, activations[index].size):
                raise ValueError("Las formas de activación y pesos no coinciden")
        losses = [float(value) for value in snapshot.get("loss_history", ())]
        if not all(math.isfinite(loss) for loss in losses):
            raise ValueError("Historial de loss no finito")
        scores = {
            action: self._optional_finite(snapshot.get("raw_scores", {}).get(action))
            for action in ACTIONS
        }
        filtered = {
            action: self._optional_finite(snapshot.get("filtered_scores", {}).get(action))
            for action in ACTIONS
        }
        event = snapshot.get("event", {})
        if not isinstance(event, dict):
            raise ValueError("El evento del snapshot debe ser un diccionario")
        self.snapshot = {
            "valid": True,
            "training_steps": int(snapshot.get("training_steps", 0)),
            "activations": activations,
            "weights": weights,
            "loss_history": losses,
            "raw_scores": scores,
            "filtered_scores": filtered,
            "safe_actions": list(snapshot.get("safe_actions", ())),
            "event": dict(event),
        }
        self._pulse_frame += 1
        self.update()

    @staticmethod
    def _copy_arrays(values: Any, *, ndim: int) -> list[np.ndarray]:
        copied = []
        for value in values:
            if hasattr(value, "detach"):
                raise ValueError("La vista solo acepta arrays desacoplados, no tensores")
            array = np.asarray(value, dtype=np.float32)
            if array.ndim != ndim or not np.isfinite(array).all():
                raise ValueError("Array de snapshot inválido")
            copied.append(array.copy())
        return copied

    @staticmethod
    def _optional_finite(value: Any) -> float | None:
        if value is None:
            return None
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("Puntaje de snapshot no finito")
        return number

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.fillRect(self.rect(), QColor("#101820"))
            painter.setPen(QColor("#e7f1f5"))
            painter.drawText(20, 27, "Radio Voz · Red neuronal de laboratorio")
            if not self.snapshot["valid"]:
                painter.setPen(QColor("#a8bbc6"))
                painter.drawText(20, 48, "Sin modelo entrenado · red en reposo")
            else:
                painter.setPen(QColor("#a8bbc6"))
                painter.drawText(20, 48, "Inferencia y pesos del último snapshot")

            graph_bottom = int(self.height() * 0.55)
            self._draw_network(painter, graph_bottom)
            self._draw_loss(painter, graph_bottom + 20)
            self._draw_scores(painter, graph_bottom + 20)
            self._draw_event(painter)
        finally:
            painter.end()

    def _draw_network(self, painter: QPainter, graph_bottom: int) -> None:
        activations, weights = self._display_layers()
        left, right = 145.0, float(self.width() - 112)
        top, bottom = 86.0, float(graph_bottom - 34)
        x_positions = np.linspace(left, right, len(activations))
        event_type = self.snapshot["event"].get("event_type")
        feedback_color = (
            QColor("#55e6a0")
            if event_type == "like"
            else QColor("#ff805e")
            if event_type == "dislike"
            else QColor("#45e6c1")
        )
        feedback_active = event_type in ("like", "dislike")
        feedback_pulse = 0.5 + 0.5 * math.sin(self._pulse_frame * 0.72)
        y_positions: list[np.ndarray] = []
        for values in activations:
            y_positions.append(
                np.linspace(top, bottom, values.size)
                if values.size > 1
                else np.asarray([(top + bottom) / 2.0])
            )

        for layer_index, matrix in enumerate(weights):
            magnitude = np.clip(np.abs(matrix), 0.0, 1.0)
            for destination in range(matrix.shape[0]):
                for source in range(matrix.shape[1]):
                    strength = float(magnitude[destination, source])
                    if strength < 0.035:
                        continue
                    positive = matrix[destination, source] >= 0
                    color = QColor("#44bfff" if positive else "#ff805e")
                    color.setAlpha(
                        min(255, 35 + round(190 * strength) + (
                            round(55 * feedback_pulse) if feedback_active else 0
                        ))
                    )
                    pen = QPen(
                        color,
                        0.35 + 1.25 * strength + (
                            0.45 * feedback_pulse if feedback_active else 0.0
                        ),
                    )
                    painter.setPen(pen)
                    painter.drawLine(
                        QPointF(x_positions[layer_index] + 5.0, y_positions[layer_index][source]),
                        QPointF(
                            x_positions[layer_index + 1] - 5.0,
                            y_positions[layer_index + 1][destination],
                        ),
                    )

        names = ("Entrada", "Oculta 1", "Oculta 2", "Salida")
        for layer_index, values in enumerate(activations):
            painter.setPen(QColor("#a8bbc6"))
            painter.drawText(QPointF(x_positions[layer_index] - 30, 75), names[layer_index])
            scale = max(float(np.max(np.abs(values))), 1e-8)
            for node_index, value in enumerate(values):
                intensity = min(1.0, abs(float(value)) / scale)
                pulse = 0.55 + 0.45 * math.sin(
                    self._pulse_frame * 0.72 + layer_index * 0.6 + node_index * 0.17
                )
                if feedback_active:
                    intensity = max(intensity, 0.16 * feedback_pulse)
                if not self.snapshot["valid"] or (intensity < 0.025 and not feedback_active):
                    color = QColor("#59666e")
                    radius = 4.2
                else:
                    color = QColor(
                        35 + round(20 * intensity),
                        90 + round(150 * intensity),
                        110 + round(135 * intensity),
                    )
                    halo = QColor(feedback_color)
                    halo.setAlpha(round(25 + 95 * intensity * pulse))
                    painter.setPen(QPen(halo, 1.4 + 1.6 * intensity * pulse))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawEllipse(
                        QPointF(x_positions[layer_index], y_positions[layer_index][node_index]),
                        4.5 + 1.5 * intensity * pulse,
                        4.5 + 1.5 * intensity * pulse,
                    )
                    radius = 3.5 + 2.0 * intensity
                painter.setPen(QPen(QColor("#b2f7e6" if intensity >= 0.025 else "#829099"), 0.7))
                painter.setBrush(color)
                painter.drawEllipse(
                    QPointF(x_positions[layer_index], y_positions[layer_index][node_index]),
                    radius,
                    radius,
                )

                if layer_index == 0:
                    label = (
                        self._INPUT_LABELS[node_index]
                        if node_index < len(self._INPUT_LABELS)
                        else f"Entrada {node_index + 1}"
                    )
                    painter.setPen(QColor("#a8bbc6"))
                    painter.drawText(
                        QRectF(4, y_positions[layer_index][node_index] - 8, left - 14, 16),
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                        label,
                    )
                elif layer_index == len(activations) - 1:
                    painter.setPen(QColor("#c5d5dc"))
                    painter.drawText(
                        QPointF(x_positions[layer_index] + 11, y_positions[layer_index][node_index] + 4),
                        ACTIONS[node_index],
                    )
        painter.setPen(QColor("#8197a4"))
        painter.drawText(
            20,
            graph_bottom - 4,
            f"Capas ocultas: {self._VISIBLE_HIDDEN_NODES} neuronas representativas · "
            f"paso {self.snapshot['training_steps']} · + azul / − naranja",
        )

    def _display_layers(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        if not self.snapshot["valid"]:
            layer_sizes = (14, self._VISIBLE_HIDDEN_NODES, self._VISIBLE_HIDDEN_NODES, len(ACTIONS))
            activations = [np.zeros(size, dtype=np.float32) for size in layer_sizes]
            weights = [
                np.zeros((layer_sizes[index + 1], layer_sizes[index]), dtype=np.float32)
                for index in range(len(layer_sizes) - 1)
            ]
            return activations, weights

        source_activations = self.snapshot["activations"]
        source_weights = self.snapshot["weights"]
        if len(source_activations) != 4 or len(source_weights) != 3:
            return self._rest_layers()
        first_hidden = self._representative_indices(source_activations[1].size)
        second_hidden = self._representative_indices(source_activations[2].size)
        action_scores = self.snapshot["raw_scores"]
        outputs = np.asarray(
            [action_scores[action] if action_scores[action] is not None else 0.0 for action in ACTIONS],
            dtype=np.float32,
        )
        activations = [
            source_activations[0].copy(),
            source_activations[1][first_hidden].copy(),
            source_activations[2][second_hidden].copy(),
            outputs,
        ]
        weights = [
            source_weights[0][first_hidden, :].copy(),
            source_weights[1][np.ix_(second_hidden, first_hidden)].copy(),
            np.repeat(source_weights[2][0, second_hidden][None, :], len(ACTIONS), axis=0),
        ]
        return activations, weights

    def _rest_layers(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        layer_sizes = (14, self._VISIBLE_HIDDEN_NODES, self._VISIBLE_HIDDEN_NODES, len(ACTIONS))
        activations = [np.zeros(size, dtype=np.float32) for size in layer_sizes]
        weights = [
            np.zeros((layer_sizes[index + 1], layer_sizes[index]), dtype=np.float32)
            for index in range(len(layer_sizes) - 1)
        ]
        return activations, weights

    @classmethod
    def _representative_indices(cls, size: int) -> np.ndarray:
        visible = min(size, cls._VISIBLE_HIDDEN_NODES)
        return np.linspace(0, size - 1, visible, dtype=np.int64)

    def _draw_loss(self, painter: QPainter, top: int) -> None:
        panel = QRectF(18, top, self.width() * 0.52 - 22, self.height() - top - 42)
        self._panel(painter, panel, "Loss por época")
        values = self.snapshot["loss_history"][-100:]
        chart = panel.adjusted(38, 29, -12, -24)
        if len(values) < 2:
            painter.setPen(QColor("#9eb0ba"))
            painter.drawText(chart, Qt.AlignmentFlag.AlignCenter, "Esperando pasos de entrenamiento…")
            return
        low, high = min(values), max(values)
        spread = max(high - low, 1e-6)
        points = [
            QPointF(
                chart.left() + index * chart.width() / (len(values) - 1),
                chart.bottom() - (value - low) / spread * chart.height(),
            )
            for index, value in enumerate(values)
        ]
        painter.setPen(QPen(QColor("#67d8bd"), 1.8))
        for start, end in zip(points, points[1:]):
            painter.drawLine(start, end)

    def _draw_scores(self, painter: QPainter, top: int) -> None:
        panel = QRectF(self.width() * 0.52 + 4, top, self.width() * 0.48 - 22, self.height() - top - 42)
        self._panel(painter, panel, "Puntaje por locución · crudo / con máscara")
        label_width = 78.0
        chart_left = panel.left() + label_width
        chart_right = panel.right() - 68
        baseline = (chart_left + chart_right) / 2.0
        extent = max(1.0, chart_right - baseline)
        raw_scores = self.snapshot["raw_scores"]
        all_values = [abs(value) for value in raw_scores.values() if value is not None]
        scale = max([1.0, *all_values])
        row_height = max(24.0, (panel.height() - 36.0) / len(ACTIONS))
        painter.setPen(QPen(QColor("#526773"), 1))
        painter.drawLine(QPointF(baseline, panel.top() + 28), QPointF(baseline, panel.bottom() - 8))
        for index, action in enumerate(ACTIONS):
            center_y = panel.top() + 35 + index * row_height
            raw = raw_scores.get(action)
            filtered = self.snapshot["filtered_scores"].get(action)
            painter.setPen(QColor("#c5d5dc"))
            painter.drawText(QPointF(panel.left() + 5, center_y + 4), action)
            if raw is not None:
                self._score_bar(painter, baseline, center_y - 4, raw, scale, extent, "#68aee8")
            if filtered is not None:
                self._score_bar(painter, baseline, center_y + 4, filtered, scale, extent, "#56d39a")
                label = f"{raw:+.2f} / {filtered:+.2f}" if raw is not None else "—"
            else:
                label = f"{raw:+.2f} / bloqueada" if raw is not None else "— / —"
                painter.setPen(QColor("#e99483"))
            painter.drawText(QPointF(chart_right + 7, center_y + 4), label)

    @staticmethod
    def _score_bar(
        painter: QPainter,
        baseline: float,
        y: float,
        score: float,
        scale: float,
        extent: float,
        color: str,
    ) -> None:
        width = min(extent, abs(score) / scale * extent)
        painter.fillRect(
            QRectF(baseline if score >= 0 else baseline - width, y - 2, width, 4),
            QColor(color),
        )

    @staticmethod
    def _panel(painter: QPainter, rectangle: QRectF, title: str) -> None:
        painter.setPen(QPen(QColor("#344955"), 1))
        painter.setBrush(QColor("#15232d"))
        painter.drawRoundedRect(rectangle, 7, 7)
        painter.setPen(QColor("#dce9ee"))
        painter.drawText(QPointF(rectangle.left() + 12, rectangle.top() + 19), title)

    def _draw_event(self, painter: QPainter) -> None:
        event = self.snapshot["event"]
        label = (
            f"{event.get('hour', '--')}:{int(event.get('minute', 0)):02d} · "
            f"RMS {event.get('rms_dbfs', '--')} dBFS · "
            f"canciones {event.get('songs_since_announcement', '--')} · "
            f"{event.get('action', '--')} · {event.get('event_type', '--')} · "
            f"reward {event.get('reward', '--')}"
        )
        painter.setPen(QColor("#a8bbc6"))
        painter.drawText(QPointF(20, self.height() - 12), label)
