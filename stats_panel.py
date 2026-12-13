from __future__ import annotations

import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import median, pstdev
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from session_stats import SessionStats
from ui_style import enable_wayland_transparency


class RmsChart(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setMinimumHeight(190)
        self._records: list[dict[str, Any]] = []

    def set_records(self, records: list[dict[str, Any]]) -> None:
        self._records = records
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        area = self.rect().adjusted(42, 12, -12, -24)
        painter.fillRect(self.rect(), QColor("#111d25"))
        painter.setPen(QPen(QColor("#344753"), 1))
        for dbfs in (-90, -60, -30, 0):
            y = area.bottom() - (dbfs + 90) / 90 * area.height()
            painter.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))
            painter.setPen(QColor("#9aabb7"))
            painter.drawText(2, round(y + 4), f"{dbfs} dB")
            painter.setPen(QPen(QColor("#344753"), 1))

        levels = [
            float(record["dbfs"])
            for record in self._records
            if record.get("event") == "level"
            and isinstance(record.get("dbfs"), (int, float))
        ][-180:]
        if len(levels) > 1:
            path = QPainterPath()
            for index, value in enumerate(levels):
                x = area.left() + index / (len(levels) - 1) * area.width()
                y = area.bottom() - (max(-90.0, min(0.0, value)) + 90.0) / 90.0 * area.height()
                point = QPointF(x, y)
                path.moveTo(point) if index == 0 else path.lineTo(point)
            painter.setPen(QPen(QColor("#54c9a9"), 2))
            painter.drawPath(path)

        latest_policy = next(
            (record for record in reversed(self._records) if record.get("event") == "policy"),
            None,
        )
        if latest_policy:
            threshold = latest_policy.get("threshold_dbfs")
            if isinstance(threshold, (int, float)):
                y = area.bottom() - (max(-90.0, min(0.0, float(threshold))) + 90.0) / 90.0 * area.height()
                painter.setPen(QPen(QColor("#f1b85b"), 1, Qt.PenStyle.DashLine))
                painter.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))
                painter.setPen(QColor("#f1b85b"))
                painter.drawText(area.right() - 115, round(y - 4), f"umbral {threshold:.1f}")


class DistributionChart(QWidget):
    _COLORS = ("#54c9a9", "#6ca9e8", "#e58f7a", "#f1b85b", "#9d8de0")

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumHeight(190)
        self._counts: Counter[str] = Counter()

    def set_records(self, records: list[dict[str, Any]]) -> None:
        self._counts = Counter(
            str(record.get("category", ""))
            for record in records
            if record.get("event") in {
                "action_started",
                "action_stopped",
                "action_blocked",
                "cooldown_wait",
            }
        )
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#111d25"))
        categories = (
            ("Manual", "manual"),
            ("Automática", "automatic"),
            ("Corte", "cut"),
            ("Cooldown", "cooldown"),
            ("Bloqueo", "blocked"),
        )
        maximum = max((self._counts[key] for _, key in categories), default=1) or 1
        row_height = max(25, (self.height() - 18) / len(categories))
        for index, (label, key) in enumerate(categories):
            y = 10 + index * row_height
            painter.setPen(QColor("#dce6ec"))
            painter.drawText(8, round(y + 17), label)
            bar = QRectF(100, y + 3, max(0, self.width() - 158), 17)
            painter.fillRect(bar, QColor("#243641"))
            value = self._counts[key]
            fill = QRectF(bar.left(), bar.top(), bar.width() * value / maximum, bar.height())
            painter.fillRect(fill, QColor(self._COLORS[index]))
            painter.drawText(round(bar.right() + 8), round(y + 17), str(value))


class StatisticsDialog(QDialog):
    def __init__(
        self,
        stats_path: Path,
        session_id: str | None = None,
        store: SessionStats | None = None,
        parent: QWidget | None = None,
        lab_data_dir: Path | None = None,
        lab_interval_30s: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Radio Voz · Estadísticas")
        self.resize(960, 720)
        self.store = store or SessionStats(stats_path)
        self._reload_from_disk = store is None
        self.session_id = session_id
        self.lab_data_dir = Path(lab_data_dir) if lab_data_dir else (
            Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
            / "radio-voz"
            / "nn_lab"
        )
        self.lab_interval_30s = lab_interval_30s
        self.lab_tab: QWidget | None = None
        self._build_ui()
        _apply_style(self)
        self.refresh()
        self._timer = QTimer(self)
        self._timer.setInterval(3000)
        self._timer.timeout.connect(self.refresh)
        self._timer.start()

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        self.tabs = QTabWidget(self)
        session_page = QWidget(self.tabs)
        layout = QVBoxLayout(session_page)
        header = QHBoxLayout()
        title = QLabel("ESTADÍSTICAS DE SESIÓN")
        title.setObjectName("appTitle")
        header.addWidget(title)
        self.session_status = QLabel("")
        self.session_status.setWordWrap(True)
        header.addWidget(self.session_status)
        header.addStretch()
        refresh_button = QPushButton("Actualizar")
        refresh_button.clicked.connect(self.refresh)
        header.addWidget(refresh_button)
        self.new_session_button = QPushButton("Nueva sesión / Limpiar vista")
        self.new_session_button.setToolTip(
            "Inicia una vista nueva sin borrar el historial ni el modelo del laboratorio."
        )
        self.new_session_button.clicked.connect(self.start_new_visual_session)
        header.addWidget(self.new_session_button)
        layout.addLayout(header)

        metrics_box = QGroupBox("Resumen")
        metrics = QGridLayout(metrics_box)
        self.metric_labels: dict[str, QLabel] = {}
        for index, (key, title_text) in enumerate(
            (
                ("rms", "RMS medio / rango"),
                ("silences", "Silencios / transiciones"),
                ("manual", "Locuciones manuales"),
                ("automatic", "Locuciones automáticas"),
                ("cut", "Cortes / detenciones"),
                ("cooldown", "Esperas por cooldown"),
                ("duration", "Duración observada"),
            )
        ):
            label = QLabel("—")
            label.setObjectName("metricValue")
            cell = QVBoxLayout()
            cell.addWidget(QLabel(title_text))
            cell.addWidget(label)
            metrics.addLayout(cell, index // 4, index % 4)
            self.metric_labels[key] = label
        layout.addWidget(metrics_box)

        charts = QHBoxLayout()
        rms_box = QGroupBox("Nivel de salida (dBFS)")
        rms_layout = QVBoxLayout(rms_box)
        self.rms_chart = RmsChart()
        rms_layout.addWidget(self.rms_chart)
        distribution_box = QGroupBox("Distribución de eventos")
        distribution_layout = QVBoxLayout(distribution_box)
        self.distribution_chart = DistributionChart()
        distribution_layout.addWidget(self.distribution_chart)
        charts.addWidget(rms_box, 3)
        charts.addWidget(distribution_box, 2)
        layout.addLayout(charts)

        details = QHBoxLayout()
        self.policy_summary = QTextEdit()
        self.policy_summary.setReadOnly(True)
        self.policy_summary.setMaximumHeight(130)
        self.policy_summary.setPlaceholderText("Evolución y razón de parámetros adaptativos")
        self.event_summary = QTextEdit()
        self.event_summary.setReadOnly(True)
        self.event_summary.setMaximumHeight(130)
        self.event_summary.setPlaceholderText("Historial de silencios, acciones y bloqueos")
        details.addWidget(self.policy_summary)
        details.addWidget(self.event_summary)
        layout.addLayout(details)
        self.tabs.addTab(session_page, "Sesión")
        self._build_lab_tab()
        root_layout.addWidget(self.tabs)
        self.tabs.currentChanged.connect(self._on_tab_changed)

    def start_new_visual_session(self) -> None:
        try:
            self.session_id = self.store.start_new_session()
        except (OSError, TypeError, ValueError) as error:
            self.session_status.setText(f"No se pudo iniciar una vista nueva: {error}")
            return
        self.session_status.setText(
            "Vista nueva; historial, eventos y modelo conservados."
        )
        self.refresh()

    def _build_lab_tab(self) -> None:
        try:
            from viz_stats import NeuralLabTab

            self.lab_tab = NeuralLabTab(
                self.lab_data_dir,
                interval_30s=self.lab_interval_30s,
                parent=self.tabs,
            )
        except ModuleNotFoundError as error:
            if error.name not in ("torch", "numpy", "matplotlib"):
                raise
            unavailable = QWidget(self.tabs)
            layout = QVBoxLayout(unavailable)
            notice = QLabel(
                f"El laboratorio neuronal no está disponible en este entorno "
                f"(falta {error.name or 'una dependencia opcional'}). Instala "
                "requirements-nn-lab.txt para activar la red, los gráficos y el "
                "entrenamiento local.\n\n"
                "Para abrir Radio Voz con el laboratorio activo desde la raíz "
                "del proyecto:\n"
                ".venv-nn/bin/python -m pip install -r requirements.txt "
                "-r requirements-nn-lab.txt\n"
                ".venv-nn/bin/python main.py\n\n"
                "Para abrir únicamente Estadísticas:\n"
                ".venv-nn/bin/python stats_panel.py"
            )
            notice.setWordWrap(True)
            layout.addWidget(notice)
            layout.addStretch()
            self.lab_tab = unavailable
        self.tabs.addTab(self.lab_tab, "Red neuronal / Lab NN")

    def _on_tab_changed(self, index: int) -> None:
        if self.lab_tab is not None and hasattr(self.lab_tab, "set_active"):
            self.lab_tab.set_active(index == self.tabs.indexOf(self.lab_tab))

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._on_tab_changed(self.tabs.currentIndex())

    def hideEvent(self, event) -> None:
        if self.lab_tab is not None and hasattr(self.lab_tab, "set_active"):
            self.lab_tab.set_active(False)
        super().hideEvent(event)

    def closeEvent(self, event) -> None:
        if self.lab_tab is not None and getattr(self.lab_tab, "is_training", False):
            self.lab_tab.status_label.setText(
                "Espera a que termine el entrenamiento antes de cerrar Estadísticas."
            )
            event.ignore()
            return
        event.accept()

    def refresh(self) -> None:
        if self._reload_from_disk:
            try:
                self.store.reload()
            except OSError as error:
                self.event_summary.setPlainText(
                    f"No se pudo actualizar el historial: {error}"
                )
                return
        records = self.store.records()
        if self.session_id:
            records = [
                record for record in records
                if record.get("session_id") == self.session_id
            ]
        elif records:
            latest_session = records[-1].get("session_id")
            records = [
                record for record in records
                if record.get("session_id") == latest_session
            ]
        records = [
            record for record in records
            if record.get("event") != "session_view_reset"
        ]
        levels = [
            float(record["dbfs"])
            for record in records
            if record.get("event") == "level"
            and isinstance(record.get("dbfs"), (int, float))
        ]
        if levels:
            average = sum(levels) / len(levels)
            self.metric_labels["rms"].setText(
                f"media {average:.1f} · mediana {median(levels):.1f} · "
                f"σ {pstdev(levels):.1f} · {min(levels):.1f}…{max(levels):.1f} dBFS"
            )
        else:
            self.metric_labels["rms"].setText("Sin muestras")

        event_counts = Counter(str(record.get("event")) for record in records)
        categories = Counter(
            str(record.get("category", ""))
            for record in records
            if record.get("event") in {"action_started", "action_stopped", "action_blocked", "cooldown_wait"}
        )
        self.metric_labels["silences"].setText(
            f"{event_counts['silence']} / {event_counts['activity']}"
        )
        self.metric_labels["manual"].setText(str(categories["manual"]))
        self.metric_labels["automatic"].setText(str(categories["automatic"]))
        self.metric_labels["cut"].setText(str(categories["cut"]))
        self.metric_labels["cooldown"].setText(str(categories["cooldown"]))
        timestamped_records: list[tuple[dict[str, Any], datetime]] = []
        for record in records:
            timestamp = record.get("timestamp")
            if isinstance(timestamp, str):
                try:
                    parsed = datetime.fromisoformat(timestamp)
                except ValueError:
                    continue
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                timestamped_records.append((record, parsed))
        if timestamped_records:
            latest_start = next(
                (
                    timestamp
                    for record, timestamp in reversed(timestamped_records)
                    if record.get("event") == "session_start"
                ),
                None,
            )
            if latest_start is not None:
                end = next(
                    (
                        timestamp
                        for record, timestamp in reversed(timestamped_records)
                        if record.get("event") == "session_end"
                        and timestamp >= latest_start
                    ),
                    datetime.now(timezone.utc),
                )
                start = latest_start
            else:
                start = min(timestamp for _, timestamp in timestamped_records)
                end = max(timestamp for _, timestamp in timestamped_records)
            elapsed_minutes = max(0, int((end - start).total_seconds() // 60))
            self.metric_labels["duration"].setText(
                f"{elapsed_minutes // 60} h {elapsed_minutes % 60:02d} min"
            )
        else:
            self.metric_labels["duration"].setText("Sin datos")
        self.rms_chart.set_records(records)
        self.distribution_chart.set_records(records)

        policies = [record for record in records if record.get("event") == "policy"][-8:]
        self.policy_summary.setPlainText(
            "\n".join(
                f"{record.get('timestamp', '')} · umbral {record.get('threshold_dbfs', 0):.1f} dBFS, "
                f"hold {record.get('hold_seconds', 0):.1f} s, espera {record.get('wait_seconds', 0):.1f} s, "
                f"cooldown {record.get('cooldown_seconds', 0):.1f} s "
                f"({'aplicada' if record.get('applied') else 'efectiva/manual'})"
                + (
                    f"; sugerida {record.get('suggested_threshold_dbfs', 0):.1f} dBFS, "
                    f"{record.get('suggested_hold_seconds', 0):.1f} s, "
                    f"{record.get('suggested_wait_seconds', 0):.1f} s, "
                    f"{record.get('suggested_cooldown_seconds', 0):.1f} s"
                    if record.get("suggested_threshold_dbfs") is not None
                    and not record.get("applied")
                    else ""
                )
                + f" — {record.get('reason', '')}"
                for record in policies
            ) or "Todavía no hay propuestas de parámetros."
        )
        weights: dict[str, list[float]] = {}
        for record in records:
            action = str(record.get("action", ""))
            if not action:
                continue
            if record.get("event") == "action_started":
                stats = weights.setdefault(action, [0.0, 0.0])
                stats[0] += (
                    0.5 if record.get("category") == "automatic" else 1.0
                ) + (0.5 if record.get("restarted") else 0.0)
            elif record.get("event") == "action_stopped":
                weights.setdefault(action, [0.0, 0.0])[1] += 1.0
        top_weights = sorted(
            (
                (action, (wins + 1.0) / (wins + losses + 2.0), wins, losses)
                for action, (wins, losses) in weights.items()
            ),
            key=lambda item: (-item[1], item[0]),
        )[:4]
        if top_weights:
            self.policy_summary.append(
                "\nPesos Beta globales aproximados (acción: media, éxitos, cortes): "
                + " · ".join(
                    f"{action}: {weight:.2f} ({wins:.1f}, {losses:.1f})"
                    for action, weight, wins, losses in top_weights
                )
            )
        history = [
            record for record in records
            if record.get("event") in {
                "silence", "activity", "suggestion", "action_started",
                "action_stopped", "action_blocked", "cooldown_wait", "stop",
            }
        ][-16:]
        self.event_summary.setPlainText(
            "\n".join(
                f"{record.get('timestamp', '')} · {record.get('event')}: "
                f"{record.get('action') or record.get('reason') or record.get('dbfs', '')}"
                for record in history
            ) or self.store.load_warning or "Todavía no hay eventos de sesión."
        )


def _apply_style(dialog: QDialog) -> None:
    use_transparency = enable_wayland_transparency(dialog)
    if use_transparency:
        surface = "rgba(16, 24, 32, 242)"
    else:
        surface = "#101820"
    dialog.setStyleSheet(
        f"""
        QWidget {{ background: {surface}; color: #e8edf2; font-size: 13px; }}
        QDialog {{ background: {surface}; }}
        QGroupBox {{ background: rgba(23, 35, 44, 245); border: 1px solid #344753;
                     border-radius: 9px; margin-top: 12px; padding: 10px; font-weight: 600; }}
        QGroupBox::title {{ subcontrol-origin: margin; left: 12px; padding: 0 5px; }}
        QLabel#appTitle {{ color: #70e0c1; font-size: 18px; font-weight: 800; }}
        QLabel#metricValue {{ color: #70e0c1; font-size: 16px; font-weight: 700; }}
        QPushButton {{ background: #263d4b; border: 1px solid #456274;
                       border-radius: 7px; padding: 8px 12px; }}
        QTextEdit {{ background: #111d25; border: 1px solid #354a56; border-radius: 5px; }}
        """
    )


def main() -> int:
    app = QApplication(sys.argv)
    stats_path = (
        Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local" / "state"))
        / "radio-voz"
        / "session_stats.jsonl"
    )
    dialog = StatisticsDialog(stats_path)
    dialog.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
