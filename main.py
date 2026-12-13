from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

os.environ.setdefault("QT_SCALE_FACTOR_ROUNDING_POLICY", "PassThrough")

from PySide6.QtCore import QLocale, QObject, QSignalBlocker, QThread, QTimer, Qt, Signal
from PySide6.QtGui import QFont, QFontDatabase, QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
import pygame
import requests

from adaptive_ai import AdaptiveAI, AdaptivePolicy
from audio_engine import AudioEngine, AudioState, round_spoken_value
from audio_monitor import AudioMonitor, AudioMonitorEvent
from session_stats import SessionStats
from stats_panel import StatisticsDialog
from ui_style import enable_wayland_transparency
from weather_service import WeatherService, WeatherSnapshot


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"
DEFAULT_CONFIG: dict[str, Any] = {
    "audio_dirs": {
        "time": "Time",
        "temperature": "Temperature",
        "humidity": "Humidity",
    },
    "audio_root": "",
    "output_dir": "output",
    "city": "",
    "latitude": 0.0,
    "longitude": 0.0,
    "weather_refresh_minutes": 10,
    "pause_ms": 650,
    "voice_volume": 1.0,
    "music_volume": 0.18,
    "debounce_ms": 700,
    "cooldown_ms": 350,
    "background_music": "",
    "use_background_music": False,
    "timer_mode": "off",
    "timer_interval_minutes": 15,
    "audio_device": "",
    "monitor_audio": False,
    "adaptive_ai_enabled": False,
    "adaptive_ai_apply_parameters": False,
    "adaptive_ai_auto_execute": False,
    "adaptive_ai_conservative": False,
    "adaptive_ai_max_per_hour": 2,
    "adaptive_ai_min_spacing_minutes": 5,
    "auto_finish_enabled": False,
    "auto_finish_action": "time",
    "silence_threshold_dbfs": -48.0,
    "silence_hold_seconds": 3.0,
    "silence_wait_seconds": 1.0,
    "auto_cooldown_seconds": 30.0,
    "quick_clips": ["", ""],
}


def load_config() -> dict[str, Any]:
    try:
        loaded = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        loaded = {}
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"No se pudo leer {CONFIG_PATH}: {error}") from error
    if not isinstance(loaded, dict):
        raise RuntimeError("config.json debe contener un objeto JSON.")
    config = {**DEFAULT_CONFIG, **loaded}
    dirs = loaded.get("audio_dirs", {})
    if not isinstance(dirs, dict):
        raise RuntimeError("audio_dirs debe ser un objeto JSON.")
    config["audio_dirs"] = {**DEFAULT_CONFIG["audio_dirs"], **dirs}
    quick_clips = config.get("quick_clips")
    if not isinstance(quick_clips, list):
        config["quick_clips"] = ["", ""]
    else:
        config["quick_clips"] = (quick_clips + ["", ""])[:2]
    return config


def resolve_audio_root(
    configured_root: str,
    app_dir: Path = ROOT,
    home_dir: Path | None = None,
    audio_dirs: dict[str, str] | None = None,
) -> Path:
    home = home_dir or Path.home()
    dirs = audio_dirs or DEFAULT_CONFIG["audio_dirs"]

    def has_audio_folders(candidate: Path) -> bool:
        return all((candidate / value).is_dir() for value in dirs.values())

    if configured_root.strip():
        candidate = Path(configured_root).expanduser()
        if not candidate.is_absolute():
            candidate = app_dir / candidate
        return candidate.resolve()
    for candidate in (
        home / "Desktop" / "Audios_Radio",
        home / "Escritorio" / "Audios_Radio",
        app_dir,
    ):
        if has_audio_folders(candidate):
            return candidate.resolve()
    return app_dir.resolve()


def _user_data_dir() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "radio-voz"


def _stats_path() -> Path:
    return (
        Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local" / "state"))
        / "radio-voz"
        / "session_stats.jsonl"
    )


def _resolved_path(value: str, base: Path) -> Path | None:
    if not value.strip():
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else base / path


class WeatherWorker(QObject):
    completed = Signal(object, str)
    failed = Signal(str)

    def __init__(self, service: WeatherService) -> None:
        super().__init__()
        self.service = service

    def run(self) -> None:
        try:
            snapshot = self.service.fetch_current()
            self.completed.emit(snapshot, "en línea")
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
            requests.RequestException,
        ) as error:
            try:
                cached = self.service.cached_current()
            except RuntimeError as cache_error:
                self.failed.emit(f"{error}; además, {cache_error}")
                return
            if cached is None:
                self.failed.emit(f"{error}; no hay datos meteorológicos en caché.")
                return
            age = self.service.describe_cache_age(cached)
            self.completed.emit(cached, f"caché sin conexión ({age})")


class RadioAnnouncer(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.config = load_config()
        self.audio_root = resolve_audio_root(
            str(self.config.get("audio_root", "")),
            ROOT,
            audio_dirs=self.config["audio_dirs"],
        )
        self.engine = self._create_engine()
        self.ai = AdaptiveAI(
            _user_data_dir() / "ai_memory.json",
            enabled=bool(self.config.get("adaptive_ai_enabled", False)),
        )
        self.ai.configure_scheduling(
            int(self.config.get("adaptive_ai_max_per_hour", 2)),
            int(self.config.get("adaptive_ai_min_spacing_minutes", 5)),
            bool(self.config.get("adaptive_ai_conservative", False)),
        )
        self.stats = SessionStats(_stats_path())
        if self.stats.load_warning:
            QTimer.singleShot(0, lambda: self.log(self.stats.load_warning))
        self._stats_window: StatisticsDialog | None = None
        self.monitor = AudioMonitor(
            float(self.config["silence_threshold_dbfs"]),
            float(self.config["silence_hold_seconds"]),
        )
        self.weather: WeatherSnapshot | None = None
        self._weather_thread: QThread | None = None
        self._weather_worker: WeatherWorker | None = None
        self._last_export_signature: tuple[Any, ...] | None = None
        self._last_timer_fire = ""
        self._next_weather_refresh = datetime.min
        self._last_silence_at: float | None = None
        self._last_announcement_at: float | None = None
        self._last_hour_action_at: float | None = None
        self._last_action: str | None = None
        self._last_action_songs = 0
        self._feedback_action: str | None = None
        self._feedback_songs = 0
        self._feedback_recorded = False
        self._songs_since_announcement = 0
        self._pending_auto_action: str | None = None
        self._pending_block_logged = False
        self._last_ai_policy_signature: tuple[float, ...] | None = None
        self._loading_settings = True

        self.setWindowTitle("Radio Voz | Panel auxiliar para Mixxx")
        self.resize(1120, 900)
        self._build_ui()
        self._load_settings()
        self._connect_controls()
        self._loading_settings = False
        self._install_shortcuts()
        self._apply_dark_theme()
        if self.device_combo.currentData():
            self._change_audio_device()

        self._pending_auto_timer = QTimer(self)
        self._pending_auto_timer.setSingleShot(True)
        self._pending_auto_timer.timeout.connect(self._run_pending_auto_action)
        self.clock_timer = QTimer(self)
        self.clock_timer.timeout.connect(self._tick)
        self.clock_timer.start(250)
        QTimer.singleShot(100, self.refresh_weather)
        if self.ai.load_warning:
            self.log(self.ai.load_warning)
        if self.monitor_toggle.isChecked() or self.auto_finish_toggle.isChecked():
            if not self._start_monitor():
                with QSignalBlocker(self.monitor_toggle):
                    self.monitor_toggle.setChecked(False)
                with QSignalBlocker(self.auto_finish_toggle):
                    self.auto_finish_toggle.setChecked(False)
                self.config["auto_finish_enabled"] = False
                self._persist_config_safely()
        self._update_status_indicators()
        self._tick()
        self._record_stat("session_start")

    def _create_engine(self) -> AudioEngine:
        return AudioEngine(
            self.audio_root,
            self.config["audio_dirs"],
            debounce_ms=int(self.config.get("debounce_ms", 700)),
            cooldown_ms=int(self.config.get("cooldown_ms", 350)),
        )

    def _build_ui(self) -> None:
        central = QWidget(self)
        outer = QVBoxLayout(central)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        layout = QVBoxLayout(content)
        scroll.setWidget(content)
        outer.addWidget(scroll)
        self.setCentralWidget(central)

        header = QHBoxLayout()
        title_block = QVBoxLayout()
        title = QLabel("RADIO VOZ")
        title.setObjectName("appTitle")
        subtitle = QLabel("Panel de locución · Mixxx")
        subtitle.setObjectName("muted")
        title_block.addWidget(title)
        title_block.addWidget(subtitle)
        self.clock_label = QLabel("--:--:--")
        self.clock_label.setObjectName("clock")
        self.date_label = QLabel("")
        self.date_label.setObjectName("muted")
        clock_block = QVBoxLayout()
        clock_block.addWidget(self.clock_label, alignment=Qt.AlignmentFlag.AlignRight)
        clock_block.addWidget(self.date_label, alignment=Qt.AlignmentFlag.AlignRight)
        header.addLayout(title_block)
        header.addStretch()
        self.statistics_button = QPushButton("Estadísticas")
        header.addWidget(self.statistics_button)
        header.addLayout(clock_block)
        layout.addLayout(header)

        status_row = QHBoxLayout()
        self.audio_state_label = self._status_chip("Audio: Listo")
        self.timer_indicator = self._status_chip("Programador inactivo")
        self.finish_indicator = self._status_chip("Auto-fin inactivo")
        for indicator in (
            self.audio_state_label,
            self.timer_indicator,
            self.finish_indicator,
        ):
            status_row.addWidget(indicator)
        self.ai_toggle = QPushButton("IA Adaptativa: OFF")
        self.ai_toggle.setObjectName("aiToggle")
        self.ai_toggle.setCheckable(True)
        self.ai_toggle.setMinimumHeight(36)
        status_row.addWidget(self.ai_toggle)
        layout.addLayout(status_row)

        weather_box = QGroupBox("Clima actual")
        weather_layout = QHBoxLayout(weather_box)
        self.weather_summary = QLabel("Consultando Open-Meteo…")
        self.weather_summary.setWordWrap(True)
        self.weather_source = QLabel("")
        self.weather_source.setObjectName("muted")
        self.refresh_button = QPushButton("Actualizar")
        self.refresh_button.clicked.connect(self.refresh_weather)
        weather_text = QVBoxLayout()
        weather_text.addWidget(self.weather_summary)
        weather_text.addWidget(self.weather_source)
        weather_layout.addLayout(weather_text, 1)
        weather_layout.addWidget(self.refresh_button)
        layout.addWidget(weather_box)

        controls = QGroupBox("Disparos al aire")
        controls_layout = QGridLayout(controls)
        self.action_buttons: dict[str, QPushButton] = {}
        for position, (action, text, callback) in enumerate(
            (
                ("time", "DECIR HORA  ·  F1", self.say_time),
                ("temperature", "TEMPERATURA  ·  F2", self.say_temperature),
                ("humidity", "HUMEDAD  ·  F3", self.say_humidity),
                ("bulletin", "BOLETÍN COMPLETO  ·  F4", self.say_full_bulletin),
            )
        ):
            button = QPushButton(text)
            button.setObjectName("actionButton")
            button.setMinimumHeight(72)
            button.clicked.connect(callback)
            controls_layout.addWidget(button, position // 2, position % 2)
            self.action_buttons[action] = button
        self.stop_button = QPushButton("DETENER AUDIO  ·  ESC")
        self.stop_button.setObjectName("stopButton")
        self.stop_button.setMinimumHeight(50)
        self.stop_button.clicked.connect(self.stop_audio)
        controls_layout.addWidget(self.stop_button, 2, 0, 1, 2)
        layout.addWidget(controls)

        jingles = QGroupBox("Jingles y pisadores rápidos")
        jingle_layout = QGridLayout(jingles)
        self.jingle_buttons: list[QPushButton] = []
        self.jingle_path_labels: list[QLabel] = []
        for index in range(2):
            button = QPushButton(f"JINGLE {index + 1}")
            button.setMinimumHeight(48)
            button.clicked.connect(lambda _checked=False, slot=index: self.play_jingle(slot))
            configure = QPushButton("Elegir clip…")
            configure.clicked.connect(
                lambda _checked=False, slot=index: self._choose_jingle(slot)
            )
            path_label = QLabel("Sin configurar")
            path_label.setObjectName("muted")
            jingle_layout.addWidget(button, index, 0)
            jingle_layout.addWidget(path_label, index, 1)
            jingle_layout.addWidget(configure, index, 2)
            self.jingle_buttons.append(button)
            self.jingle_path_labels.append(path_label)
        layout.addWidget(jingles)

        automation = QGroupBox("Automatización y monitor de salida")
        automation_layout = QGridLayout(automation)
        self.monitor_toggle = QCheckBox("Monitorear salida Mixxx (PulseAudio/PipeWire)")
        self.monitor_state_label = QLabel("Monitor apagado")
        self.monitor_state_label.setObjectName("muted")
        self.level_bar = QProgressBar()
        self.level_bar.setRange(0, 60)
        self.level_bar.setValue(0)
        self.level_bar.setTextVisible(False)
        self.dbfs_label = QLabel("-- dBFS")
        self.auto_finish_toggle = QCheckBox("Disparar al terminar música (silencio)")
        self.auto_action_combo = QComboBox()
        for label, value in (
            ("Decir hora", "time"),
            ("Temperatura", "temperature"),
            ("Humedad", "humidity"),
            ("Boletín completo", "bulletin"),
            ("Jingle 1", "jingle1"),
            ("Jingle 2", "jingle2"),
            ("Acción sugerida por IA", "ai"),
        ):
            self.auto_action_combo.addItem(label, value)
        self.silence_threshold = self._double_spin(-65.0, -35.0, 1, " dBFS")
        self.silence_hold = self._double_spin(3.0, 20.0, 0.5, " s")
        self.silence_wait = self._double_spin(1.0, 15, 0.25, " s")
        self.auto_cooldown = self._double_spin(30, 300, 1, " s")
        self.timer_mode = QComboBox()
        self.timer_mode.addItem("Desactivado", "off")
        self.timer_mode.addItem("Cada hora (:00)", "hourly")
        self.timer_mode.addItem("Cada media hora (:00 y :30)", "half_hour")
        self.timer_mode.addItem("Cada N minutos", "interval")
        self.timer_interval = QSpinBox()
        self.timer_interval.setRange(1, 120)
        self.timer_interval.setSuffix(" min")
        self.countdown_label = QLabel("Programador desactivado")
        self.countdown_label.setObjectName("muted")
        self.ai_auto_execute = QCheckBox("Permitir que IA ejecute su sugerencia automáticamente")
        self.ai_apply_parameters = QCheckBox(
            "Aplicar parámetros IA automáticamente (desactivado = solo sugerir)"
        )
        self.ai_conservative = QCheckBox("Modo conservador")
        self.ai_max_per_hour = QSpinBox()
        self.ai_max_per_hour.setRange(1, 5)
        self.ai_max_per_hour.setSuffix(" por hora")
        self.ai_min_spacing = QSpinBox()
        self.ai_min_spacing.setRange(1, 60)
        self.ai_min_spacing.setSuffix(" min")
        self.ai_like_button = QPushButton("Me gustó")
        self.ai_like_button.setObjectName("likeButton")
        self.ai_dislike_button = QPushButton("No me gustó")
        self.ai_dislike_button.setObjectName("stopButton")
        self.reset_ai_button = QPushButton("Reiniciar memoria IA")
        self.ai_suggestion_label = QLabel("Sugerencia: activa el monitor para analizar la salida.")
        self.ai_suggestion_label.setWordWrap(True)

        automation_layout.addWidget(self.monitor_toggle, 0, 0, 1, 2)
        automation_layout.addWidget(self.monitor_state_label, 0, 2)
        automation_layout.addWidget(self.level_bar, 1, 0, 1, 2)
        automation_layout.addWidget(self.dbfs_label, 1, 2)
        automation_layout.addWidget(self.auto_finish_toggle, 2, 0, 1, 2)
        automation_layout.addWidget(QLabel("Acción al fin de pista"), 2, 2)
        automation_layout.addWidget(self.auto_action_combo, 2, 3)
        automation_layout.addWidget(QLabel("Umbral / espera de silencio"), 3, 0)
        automation_layout.addWidget(self.silence_threshold, 3, 1)
        automation_layout.addWidget(self.silence_hold, 3, 2)
        automation_layout.addWidget(QLabel("Espera / cooldown automático"), 4, 0)
        automation_layout.addWidget(self.silence_wait, 4, 1)
        automation_layout.addWidget(self.auto_cooldown, 4, 2)
        automation_layout.addWidget(QLabel("Programador"), 5, 0)
        automation_layout.addWidget(self.timer_mode, 5, 1)
        automation_layout.addWidget(QLabel("Intervalo"), 5, 2)
        automation_layout.addWidget(self.timer_interval, 5, 3)
        automation_layout.addWidget(self.countdown_label, 6, 0, 1, 4)
        automation_layout.addWidget(self.ai_auto_execute, 7, 0, 1, 3)
        automation_layout.addWidget(self.reset_ai_button, 7, 3)
        automation_layout.addWidget(self.ai_apply_parameters, 8, 0, 1, 4)
        automation_layout.addWidget(self.ai_conservative, 9, 0)
        automation_layout.addWidget(QLabel("Máximo IA"), 9, 1)
        automation_layout.addWidget(self.ai_max_per_hour, 9, 2)
        automation_layout.addWidget(QLabel("Espaciado"), 9, 3)
        automation_layout.addWidget(self.ai_min_spacing, 10, 0)
        automation_layout.addWidget(self.ai_like_button, 10, 1)
        automation_layout.addWidget(self.ai_dislike_button, 10, 2, 1, 2)
        automation_layout.addWidget(self.ai_suggestion_label, 11, 0, 1, 4)
        layout.addWidget(automation)

        settings = QGroupBox("Preferencias de cabina")
        settings_form = QFormLayout(settings)
        self.audio_root_edit = QLineEdit()
        audio_root_button = QPushButton("Examinar…")
        audio_root_button.clicked.connect(self._choose_audio_root)
        self.audio_root_detected = QLabel("")
        self.audio_root_detected.setObjectName("muted")
        settings_form.addRow(
            "Carpeta de audios",
            self._field_with_button(self.audio_root_edit, audio_root_button),
        )
        settings_form.addRow("", self.audio_root_detected)
        self.output_edit = QLineEdit()
        output_button = QPushButton("Examinar…")
        output_button.clicked.connect(self._choose_output_dir)
        settings_form.addRow(
            "Exportaciones Mixxx",
            self._field_with_button(self.output_edit, output_button),
        )
        self.city_edit = QLineEdit()
        settings_form.addRow("Ciudad", self.city_edit)
        coordinate_row = QHBoxLayout()
        self.latitude_spin = self._double_spin(-90, 90, 0.01, "")
        self.latitude_spin.setDecimals(4)
        self.longitude_spin = self._double_spin(-180, 180, 0.01, "")
        self.longitude_spin.setDecimals(4)
        coordinate_row.addWidget(QLabel("Lat"))
        coordinate_row.addWidget(self.latitude_spin)
        coordinate_row.addWidget(QLabel("Lon"))
        coordinate_row.addWidget(self.longitude_spin)
        settings_form.addRow("Coordenadas", coordinate_row)
        self.music_edit = QLineEdit()
        music_button = QPushButton("Elegir…")
        music_button.clicked.connect(self._choose_music)
        settings_form.addRow(
            "Cortina musical",
            self._field_with_button(self.music_edit, music_button),
        )
        self.music_enabled = QCheckBox("Usar cortina y ducking en el boletín")
        settings_form.addRow("", self.music_enabled)
        self.pause_spin = QSpinBox()
        self.pause_spin.setRange(0, 5000)
        self.pause_spin.setSuffix(" ms")
        settings_form.addRow("Pausa entre frases", self.pause_spin)
        volume_row = QHBoxLayout()
        self.voice_volume = self._double_spin(0, 1, 0.05, "")
        self.voice_volume.setDecimals(2)
        self.music_volume = self._double_spin(0, 1, 0.05, "")
        self.music_volume.setDecimals(2)
        volume_row.addWidget(QLabel("Voz"))
        volume_row.addWidget(self.voice_volume)
        volume_row.addWidget(QLabel("Cortina"))
        volume_row.addWidget(self.music_volume)
        settings_form.addRow("Volumen", volume_row)
        self.device_combo = QComboBox()
        self.device_combo.addItem("Dispositivo predeterminado", "")
        for device in AudioEngine.available_devices():
            self.device_combo.addItem(device, device)
        settings_form.addRow("Salida de voz", self.device_combo)
        self.save_button = QPushButton("Guardar preferencias")
        settings_form.addRow("", self.save_button)
        layout.addWidget(settings)

        self.activity_log = QTextEdit()
        self.activity_log.setReadOnly(True)
        self.activity_log.setMaximumHeight(160)
        self.activity_log.setPlaceholderText("Registro de actividad…")
        layout.addWidget(self.activity_log)

    @staticmethod
    def _status_chip(text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("statusChip")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        return label

    @staticmethod
    def _field_with_button(field: QLineEdit, button: QPushButton) -> QWidget:
        container = QWidget()
        row = QHBoxLayout(container)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(field, 1)
        row.addWidget(button)
        return container

    @staticmethod
    def _double_spin(minimum: float, maximum: float, step: float, suffix: str) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setSingleStep(step)
        spin.setSuffix(suffix)
        spin.setDecimals(2)
        return spin

    def _load_settings(self) -> None:
        self.city_edit.setText(str(self.config["city"]))
        self.latitude_spin.setValue(float(self.config["latitude"]))
        self.longitude_spin.setValue(float(self.config["longitude"]))
        self.audio_root_edit.setText(str(self.config.get("audio_root", "")))
        self.audio_root_edit.setPlaceholderText(f"Automático: {self.audio_root}")
        self.audio_root_detected.setText(f"Usando: {self.audio_root}")
        self.output_edit.setText(str(self.config.get("output_dir", "output")))
        self.music_edit.setText(str(self.config.get("background_music", "")))
        self.music_enabled.setChecked(bool(self.config.get("use_background_music", False)))
        self.pause_spin.setValue(int(self.config.get("pause_ms", 650)))
        self.voice_volume.setValue(float(self.config.get("voice_volume", 1.0)))
        self.music_volume.setValue(float(self.config.get("music_volume", 0.18)))
        self.silence_threshold.setValue(float(self.config["silence_threshold_dbfs"]))
        self.silence_hold.setValue(float(self.config["silence_hold_seconds"]))
        self.silence_wait.setValue(float(self.config["silence_wait_seconds"]))
        self.auto_cooldown.setValue(float(self.config["auto_cooldown_seconds"]))
        self.monitor_toggle.setChecked(bool(self.config.get("monitor_audio", False)))
        self.auto_finish_toggle.setChecked(bool(self.config.get("auto_finish_enabled", False)))
        self.ai_toggle.setChecked(bool(self.config.get("adaptive_ai_enabled", False)))
        self.ai_auto_execute.setChecked(
            bool(self.config.get("adaptive_ai_auto_execute", False))
        )
        self.ai_apply_parameters.setChecked(
            bool(self.config.get("adaptive_ai_apply_parameters", False))
        )
        self.ai_conservative.setChecked(
            bool(self.config.get("adaptive_ai_conservative", False))
        )
        self.ai_max_per_hour.setValue(
            int(self.config.get("adaptive_ai_max_per_hour", 2))
        )
        self.ai_min_spacing.setValue(
            int(self.config.get("adaptive_ai_min_spacing_minutes", 5))
        )
        self.ai_auto_execute.setEnabled(self.ai.enabled)
        self.ai_apply_parameters.setEnabled(self.ai.enabled)
        action_index = self.auto_action_combo.findData(
            self.config.get("auto_finish_action", "time")
        )
        if action_index >= 0:
            self.auto_action_combo.setCurrentIndex(action_index)
        self.timer_interval.setValue(int(self.config.get("timer_interval_minutes", 15)))
        timer_index = self.timer_mode.findData(self.config.get("timer_mode", "off"))
        if timer_index >= 0:
            self.timer_mode.setCurrentIndex(timer_index)
        device_index = self.device_combo.findData(self.config.get("audio_device", ""))
        if device_index >= 0:
            self.device_combo.setCurrentIndex(device_index)
        for index, value in enumerate(self.config["quick_clips"]):
            self._set_jingle_label(index, str(value))

    def _connect_controls(self) -> None:
        self.monitor_toggle.toggled.connect(self._on_monitor_toggled)
        self.auto_finish_toggle.toggled.connect(self._on_auto_finish_toggled)
        self.ai_toggle.toggled.connect(self._on_ai_toggled)
        self.ai_auto_execute.toggled.connect(self._on_ai_auto_execute_toggled)
        self.ai_apply_parameters.toggled.connect(self._on_ai_apply_parameters_toggled)
        self.ai_like_button.clicked.connect(self._record_ai_like)
        self.ai_dislike_button.clicked.connect(self._record_ai_dislike)
        self.reset_ai_button.clicked.connect(self._reset_ai_memory)
        self.statistics_button.clicked.connect(self._open_statistics)
        self.timer_mode.currentIndexChanged.connect(self._persist_timer_settings)
        self.timer_interval.valueChanged.connect(self._persist_timer_settings)
        self.device_combo.currentIndexChanged.connect(self._change_audio_device)
        self.save_button.clicked.connect(self.save_settings)

    def _install_shortcuts(self) -> None:
        for key, callback in (
            ("F1", self.say_time),
            ("F2", self.say_temperature),
            ("F3", self.say_humidity),
            ("F4", self.say_full_bulletin),
            ("Escape", self.stop_audio),
        ):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.activated.connect(callback)

    def _apply_dark_theme(self) -> None:
        wayland = enable_wayland_transparency(self)
        if wayland:
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
            main_surface = "rgba(16, 24, 32, 242)"
            group_surface = "rgba(23, 35, 44, 245)"
        else:
            main_surface = "#101820"
            group_surface = "#17232c"
        self.setStyleSheet(
            f"""
            QWidget {{ background: {main_surface}; color: #e8edf2; font-size: 13px; }}
            QMainWindow {{ background: {main_surface}; }}
            QGroupBox {{ background: {group_surface}; border: 1px solid #344753;
                        border-radius: 9px; margin-top: 13px; padding: 12px;
                        font-weight: 600; }}
            QGroupBox::title {{ subcontrol-origin: margin; left: 13px; padding: 0 5px; }}
            QLabel#appTitle {{ color: #70e0c1; font-size: 20px; font-weight: 800; }}
            QLabel#clock {{ color: #70e0c1; font-size: 43px; font-weight: 700; }}
            QLabel#muted {{ color: #9aabb7; }}
            QLabel#statusChip {{ background: #243641; color: #c6d6df; border-radius: 11px;
                                padding: 7px 10px; font-weight: 600; }}
            QPushButton {{ background: #263d4b; border: 1px solid #456274;
                          border-radius: 7px; padding: 8px 12px; font-weight: 600; }}
            QPushButton:hover {{ background: #315367; }}
            QPushButton:pressed {{ background: #1d7d76; }}
            QPushButton#actionButton {{ background: #1d4b55; border-color: #347d7c;
                                       color: #efffff; font-size: 16px; }}
            QPushButton#actionButton:hover {{ background: #286769; }}
            QPushButton#stopButton {{ background: #7d3439; border-color: #b64c52;
                                     color: white; font-size: 15px; }}
            QPushButton#stopButton:hover {{ background: #9a3e45; }}
            QPushButton#likeButton {{ background: #245c4b; border-color: #3a9a75;
                                     color: #e8fff5; }}
            QPushButton#likeButton:hover {{ background: #2e765d; }}
            QPushButton#aiToggle {{ background: #4a3b2a; border-color: #a77a3b;
                                   color: #ffe4ae; font-weight: 700; }}
            QPushButton#aiToggle:checked {{ background: #145e50; border-color: #4ab99a;
                                           color: #e8fff5; }}
            QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit, QProgressBar {{
                background: #111d25; border: 1px solid #354a56; border-radius: 5px;
                padding: 5px; selection-background-color: #267c77;
            }}
            QProgressBar {{ padding: 0; border-radius: 4px; text-align: center; }}
            QProgressBar::chunk {{ background: #54c9a9; border-radius: 4px; }}
            QCheckBox {{ spacing: 8px; }}
            QScrollArea, QScrollArea > QWidget > QWidget {{ border: 0; }}
            """
        )

    def log(self, message: str) -> None:
        if not hasattr(self, "activity_log"):
            return
        self.activity_log.append(f"[{datetime.now():%H:%M:%S}] {message}")

    def _record_stat(self, event: str, **values: Any) -> None:
        try:
            self.stats.record(event, **values)
        except (OSError, TypeError, ValueError) as error:
            self.log(f"No se pudo guardar estadística ({event}): {error}")

    def _open_statistics(self) -> None:
        if self._stats_window is None:
            self._stats_window = StatisticsDialog(
                self.stats.path,
                session_id=self.stats.session_id,
                store=self.stats,
                parent=self,
                lab_data_dir=_user_data_dir() / "nn_lab",
            )
            self._stats_window.finished.connect(
                lambda _result: setattr(self, "_stats_window", None)
            )
        self._stats_window.show()
        self._stats_window.raise_()
        self._stats_window.activateWindow()

    def refresh_weather(self) -> None:
        if self._weather_thread is not None and self._weather_thread.isRunning():
            return
        service = WeatherService(
            _user_data_dir() / "weather.json",
            self.latitude_spin.value(),
            self.longitude_spin.value(),
            self.city_edit.text().strip(),
        )
        thread = QThread(self)
        worker = WeatherWorker(service)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.completed.connect(self._weather_received)
        worker.failed.connect(self._weather_failed)
        worker.completed.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._weather_thread_finished)
        self._weather_thread = thread
        self._weather_worker = worker
        self.refresh_button.setEnabled(False)
        thread.start()

    def _weather_thread_finished(self) -> None:
        self._weather_thread = None
        self._weather_worker = None
        self.refresh_button.setEnabled(True)

    def _weather_received(self, snapshot: WeatherSnapshot, source: str) -> None:
        self.weather = snapshot
        self.weather_summary.setText(
            f"{self.city_edit.text().strip() or 'Ubicación'}   ·   "
            f"{round_spoken_value(snapshot.temperature_c)} °C   ·   "
            f"Humedad {snapshot.humidity_percent}%   ·   "
            f"Sensación {round_spoken_value(snapshot.feels_like_c)} °C   ·   "
            f"{snapshot.condition}"
        )
        self.weather_source.setText(f"Open-Meteo · {source}")
        self._next_weather_refresh = datetime.now() + timedelta(
            minutes=max(1, int(self.config.get("weather_refresh_minutes", 10)))
        )
        self.log(f"Clima actualizado ({source}).")
        self._export_current(force=False)

    def _weather_failed(self, message: str) -> None:
        self.weather_source.setText("Sin datos meteorológicos")
        self.log(f"Error de clima: {message}")
        self._next_weather_refresh = datetime.now() + timedelta(
            minutes=max(1, int(self.config.get("weather_refresh_minutes", 10)))
        )

    def _tick(self) -> None:
        now = datetime.now()
        self.clock_label.setText(now.strftime("%H:%M:%S"))
        self.date_label.setText(
            QLocale("es_PE").toString(now.date(), "dddd, d 'de' MMMM 'de' yyyy")
        )
        if now >= self._next_weather_refresh:
            self.refresh_weather()
        self._drain_monitor_events()
        self.audio_state_label.setText(self._audio_state_text(self.engine.tick()))
        self._update_status_indicators()
        self._export_current(force=False)
        self._update_timer(now)

    @staticmethod
    def _audio_state_text(state: AudioState) -> str:
        return {
            AudioState.IDLE: "Audio: Listo",
            AudioState.BUILDING: "Audio: Construyendo",
            AudioState.PLAYING: "Audio: Reproduciendo",
            AudioState.COOLDOWN: "Audio: Enfriamiento",
        }[state]

    def _update_status_indicators(self) -> None:
        timer_enabled = self.timer_mode.currentData() != "off"
        self.timer_indicator.setText(
            "Programador activo" if timer_enabled else "Programador inactivo"
        )
        self.finish_indicator.setText(
            "Auto-fin de pista ON"
            if self.auto_finish_toggle.isChecked()
            else "Auto-fin de pista OFF"
        )
        self.ai_toggle.setText(
            "IA Adaptativa: ON" if self.ai.enabled else "IA Adaptativa: OFF"
        )
        self.ai_auto_execute.setEnabled(self.ai.enabled)
        self.ai_apply_parameters.setEnabled(self.ai.enabled)
        self.audio_state_label.setText(self._audio_state_text(self.engine.state))

    def _export_current(self, force: bool) -> None:
        signature = (
            datetime.now().strftime("%Y-%m-%d %H:%M"),
            None if self.weather is None else self.weather.temperature_c,
            None if self.weather is None else self.weather.humidity_percent,
            str(self._output_dir()),
        )
        if not force and signature == self._last_export_signature:
            return
        try:
            now = datetime.now()
            time_sections = [self.engine.time_clips(now, self.log)]
            exports = {self._output_dir() / "hora_actual.mp3": time_sections}
            if self.weather is not None:
                weather_sections = self._weather_sections()
                exports[self._output_dir() / "clima_actual.mp3"] = weather_sections
                exports[self._output_dir() / "boletin_actual.mp3"] = [
                    *time_sections,
                    *weather_sections,
                ]
            completed = self.engine.export_files(
                exports,
                pause_ms=self.pause_spin.value(),
                voice_volume=self.voice_volume.value(),
                music_for=(
                    self._background_path()
                    if self.music_enabled.isChecked()
                    else None
                ),
                music_volume=self.music_volume.value(),
            )
            if completed:
                self._last_export_signature = signature
                self.log("Samplers de Mixxx actualizados.")
        except (OSError, RuntimeError, ValueError, pygame.error) as error:
            self.log(f"No se pudo completar la exportación automática: {error}")

    def _weather_sections(self) -> list[list[Path]]:
        if self.weather is None:
            raise RuntimeError("Todavía no hay datos meteorológicos.")
        temperature = self.engine.temperature_clip(self.weather.temperature_c, self.log)
        humidity = self.engine.humidity_clip(self.weather.humidity_percent, self.log)
        return [[temperature], [humidity]]

    def _voice_play(
        self,
        sections: list[list[Path]],
        *,
        action: str,
        pause: bool = False,
        music: bool = False,
        automatic: bool = False,
    ) -> bool:
        try:
            started = self.engine.play(
                sections,
                pause_ms=self.pause_spin.value() if pause else 0,
                voice_volume=self.voice_volume.value(),
                background_music=(
                    self._background_path()
                    if music and self.music_enabled.isChecked()
                    else None
                ),
                music_volume=self.music_volume.value(),
                restart_if_busy=True,
            )
        except (OSError, RuntimeError, ValueError, pygame.error) as error:
            self.log(f"No se pudo reproducir {action}: {error}")
            self._record_stat(
                "action_blocked",
                category="blocked",
                action=action,
                reason="playback_error",
                automatic=automatic,
            )
            if not automatic:
                QMessageBox.warning(self, "Error de audio", str(error))
            return False
        if not started:
            self.log(f"Disparo {action} ocupado por una construcción de audio.")
            self._record_stat(
                "action_blocked",
                category="blocked",
                action=action,
                reason="engine_busy",
                automatic=automatic,
            )
            return False
        was_restarted = self.engine.last_playback_restarted
        self._last_action = action
        self._last_announcement_at = time.monotonic()
        if action in ("time", "bulletin"):
            self._last_hour_action_at = time.monotonic()
        songs_since_last = self._songs_since_announcement
        self._last_action_songs = songs_since_last
        self._feedback_action = action
        self._feedback_songs = songs_since_last
        self._feedback_recorded = False
        self._songs_since_announcement = 0
        self.log(
            f"Locución {action} iniciada/reiniciada"
            + (" automáticamente." if automatic else ".")
        )
        self._record_stat(
            "action_started",
            category="automatic" if automatic else "manual",
            action=action,
            restarted=was_restarted,
        )
        if self.ai.enabled:
            try:
                seconds_since_silence = (
                    time.monotonic() - self._last_silence_at
                    if self._last_silence_at is not None
                    else None
                )
                self.ai.record_action(
                    action,
                    datetime.now().hour,
                    songs_since_last,
                    restarted=was_restarted,
                    seconds_since_silence=seconds_since_silence,
                    automatic=automatic,
                )
            except (OSError, RuntimeError, ValueError) as error:
                self.log(f"No se pudo guardar el aprendizaje: {error}")
        return True

    def _dispatch_action(self, action: str, automatic: bool = False) -> bool:
        now = datetime.now()
        pause = False
        music = False
        try:
            if action == "time":
                sections = [self.engine.time_clips(now, self.log)]
            elif action == "temperature":
                if self.weather is None:
                    self.log("No hay temperatura disponible; actualiza el clima primero.")
                    return False
                sections = [[self.engine.temperature_clip(self.weather.temperature_c, self.log)]]
            elif action == "humidity":
                if self.weather is None:
                    self.log("No hay humedad disponible; actualiza el clima primero.")
                    return False
                sections = [[self.engine.humidity_clip(self.weather.humidity_percent, self.log)]]
            elif action == "bulletin":
                if self.weather is None:
                    self.log("No hay clima disponible para el boletín.")
                    return False
                sections = [self.engine.time_clips(now, self.log), *self._weather_sections()]
                pause = True
                music = True
            elif action in ("jingle1", "jingle2"):
                index = int(action[-1]) - 1
                clip = _resolved_path(str(self.config["quick_clips"][index]), self.audio_root)
                if clip is None or not clip.is_file():
                    self.log(f"Configura primero el clip de Jingle {index + 1}.")
                    return False
                sections = [[clip]]
            else:
                self.log(f"Acción desconocida: {action}")
                return False
        except (OSError, RuntimeError, ValueError, pygame.error) as error:
            self.log(f"No se pudo preparar {self._action_label(action)}: {error}")
            if not automatic:
                QMessageBox.warning(self, "Clips de audio", str(error))
            return False

        started = self._voice_play(
            sections,
            action=action,
            pause=pause,
            music=music,
            automatic=automatic,
        )
        if started:
            self._export_current(force=True)
        return started

    def say_time(self) -> None:
        self._dispatch_action("time")

    def say_temperature(self) -> None:
        self._dispatch_action("temperature")

    def say_humidity(self) -> None:
        self._dispatch_action("humidity")

    def say_full_bulletin(self) -> None:
        self._dispatch_action("bulletin")

    def play_jingle(self, index: int) -> None:
        if index not in (0, 1):
            raise ValueError("El índice de jingle debe ser 0 o 1.")
        self._dispatch_action(f"jingle{index + 1}")

    def stop_audio(self) -> None:
        previous_state = self.engine.state
        was_active = previous_state in (AudioState.BUILDING, AudioState.PLAYING)
        if previous_state is AudioState.PLAYING and self.ai.enabled:
            try:
                self.ai.record_stop(
                    self._last_action,
                    datetime.now().hour,
                    self._last_action_songs,
                )
            except (OSError, RuntimeError, ValueError) as error:
                self.log(f"No se pudo guardar la intervención de Stop: {error}")
        self.engine.stop()
        if was_active:
            self._record_stat(
                "action_stopped",
                category="cut",
                action=self._last_action or "",
                state=previous_state.value,
            )
        self._record_stat("stop", interrupted=was_active)
        self._last_action = None
        self.log("Audio detenido.")

    def _manual_policy(self):
        manual = AdaptivePolicy(
            self.silence_threshold.value(),
            self.silence_wait.value(),
            self.auto_cooldown.value(),
            self.silence_hold.value(),
        )
        proposed = (
            self.ai.policy(
                self.silence_threshold.value(),
                self.silence_wait.value(),
                self.auto_cooldown.value(),
                self.silence_hold.value(),
            )
            if self.ai.enabled
            else manual
        )
        apply_proposal = (
            self.ai.enabled and self.ai_apply_parameters.isChecked()
        )
        effective = proposed if apply_proposal else manual
        signature = (
            round(effective.silence_threshold_dbfs, 1),
            round(effective.hold_seconds, 1),
            round(effective.wait_seconds, 1),
            round(effective.cooldown_seconds, 1),
            round(proposed.silence_threshold_dbfs, 1),
            round(proposed.hold_seconds, 1),
            round(proposed.wait_seconds, 1),
            round(proposed.cooldown_seconds, 1),
            float(apply_proposal),
        )
        if signature != self._last_ai_policy_signature:
            reason = (
                self.ai.policy_reason() if self.ai.enabled else "IA desactivada"
            )
            if self.ai.enabled:
                disposition = (
                    "aplicada" if apply_proposal else "solo sugerida"
                )
                self.log(
                    "IA adaptativa: propuesta "
                    f"umbral {proposed.silence_threshold_dbfs:.1f} dBFS, "
                    f"hold-time {proposed.hold_seconds:.1f} s, "
                    f"espera {proposed.wait_seconds:.1f} s, "
                    f"cooldown {proposed.cooldown_seconds:.1f} s "
                    f"({disposition}; efectivo {effective.silence_threshold_dbfs:.1f} dBFS, "
                    f"hold {effective.hold_seconds:.1f} s, espera {effective.wait_seconds:.1f} s, "
                    f"cooldown {effective.cooldown_seconds:.1f} s; {reason})."
                )
            else:
                self.log(
                    "Parámetros manuales efectivos: "
                    f"{effective.silence_threshold_dbfs:.1f} dBFS, "
                    f"hold {effective.hold_seconds:.1f} s, "
                    f"espera {effective.wait_seconds:.1f} s, "
                    f"cooldown {effective.cooldown_seconds:.1f} s."
                )
            self._record_stat(
                "policy",
                threshold_dbfs=effective.silence_threshold_dbfs,
                hold_seconds=effective.hold_seconds,
                wait_seconds=effective.wait_seconds,
                cooldown_seconds=effective.cooldown_seconds,
                suggested_threshold_dbfs=proposed.silence_threshold_dbfs,
                suggested_hold_seconds=proposed.hold_seconds,
                suggested_wait_seconds=proposed.wait_seconds,
                suggested_cooldown_seconds=proposed.cooldown_seconds,
                applied=apply_proposal,
                reason=reason,
            )
            self._last_ai_policy_signature = signature
        return effective

    def _drain_monitor_events(self) -> None:
        for event in self.monitor.drain_events():
            self._handle_monitor_event(event)

    def _handle_monitor_event(self, event: AudioMonitorEvent) -> None:
        if event.kind == "level" and event.dbfs is not None:
            dbfs = event.dbfs
            self.level_bar.setValue(max(0, min(60, int(dbfs + 60))))
            self.dbfs_label.setText(f"{dbfs:.1f} dBFS")
            try:
                self.stats.record_level(dbfs)
            except (OSError, TypeError, ValueError) as error:
                self.log(f"No se pudo guardar nivel RMS: {error}")
            if self.ai.enabled:
                try:
                    self.ai.observe_audio_level(dbfs, self.silence_threshold.value())
                except OSError as error:
                    self.log(f"No se pudo guardar el nivel aprendido: {error}")
            policy = self._manual_policy()
            try:
                self.monitor.configure(
                    policy.silence_threshold_dbfs,
                    policy.hold_seconds,
                )
            except ValueError as error:
                self.log(f"Parámetros de monitor inválidos: {error}")
            return
        if event.kind == "status":
            self.monitor_state_label.setText(event.message)
            return
        if event.kind == "error":
            self.log(f"Monitor Mixxx: {event.message}")
            self.monitor_state_label.setText("Monitor desconectado")
            self._disable_monitor_controls()
            return
        if event.kind == "activity":
            self._record_stat("activity", dbfs=event.dbfs)
            self._last_silence_at = None
            self._pending_auto_timer.stop()
            self._pending_auto_action = None
            self._pending_block_logged = False
            self.monitor_state_label.setText("Audio activo")
            return
        if event.kind == "silence":
            self._on_silence_detected(event)

    def _on_silence_detected(self, event: AudioMonitorEvent) -> None:
        now = time.monotonic()
        policy = self._manual_policy()
        self._last_silence_at = now
        self._songs_since_announcement += 1
        self._record_stat(
            "silence",
            dbfs=event.dbfs,
            duration_seconds=round(event.silence_seconds, 2),
            songs_since_announcement=self._songs_since_announcement,
        )
        self.monitor_state_label.setText(
            f"Silencio {event.silence_seconds:.1f} s · posible fin de pista"
        )
        suggestion: str | None = None
        if self.ai.enabled:
            suggestion = self.ai.recommend_action(
                datetime.now().hour,
                datetime.now().minute,
                self._songs_since_announcement,
            )
            self._feedback_action = suggestion
            self._feedback_songs = self._songs_since_announcement
            self._feedback_recorded = False
            self.ai_suggestion_label.setText(
                f"Sugerencia IA: {self._action_label(suggestion)} "
                f"({self._songs_since_announcement} silencios desde la última locución). "
                + self.ai.daily_summary()
            )
            self._record_stat(
                "suggestion",
                action=suggestion,
                songs_since_announcement=self._songs_since_announcement,
            )
        else:
            self.ai_suggestion_label.setText("IA apagada; sin sugerencia adaptativa.")
        if not self.auto_finish_toggle.isChecked():
            self.log("Silencio detectado; auto-fin de pista está apagado.")
            return

        selected = str(self.auto_action_combo.currentData())
        if selected == "ai":
            if not self.ai.enabled:
                self.log("La acción IA requiere activar IA Adaptativa.")
                return
            if not self.ai_auto_execute.isChecked():
                self.log(f"Sugerencia disponible ({self._action_label(suggestion or 'time')}); ejecución IA apagada.")
                return
            selected = suggestion or "time"
        self._pending_auto_action = selected
        self._pending_block_logged = False
        cooldown_remaining = (
            max(
                0.0,
                policy.cooldown_seconds - (now - self._last_announcement_at),
            )
            if self._last_announcement_at is not None
            else 0.0
        )
        delay = max(policy.wait_seconds, cooldown_remaining)
        self._pending_auto_timer.start(round(delay * 1000))
        if cooldown_remaining > policy.wait_seconds:
            self._record_stat(
                "cooldown_wait",
                category="cooldown",
                action=selected,
                remaining_seconds=round(cooldown_remaining, 2),
            )
        self.log(
            f"Fin de pista: {self._action_label(selected)} en {delay:.1f} s "
            "(si la salida sigue en silencio)."
            + (
                " En espera de terminar el cooldown."
                if cooldown_remaining > policy.wait_seconds
                else ""
            )
        )

    def _run_pending_auto_action(self) -> None:
        action = self._pending_auto_action
        self._pending_auto_action = None
        if action is None or not self.auto_finish_toggle.isChecked():
            self._pending_block_logged = False
            return
        if not self.monitor.running or not self.monitor.is_quiet:
            self._pending_block_logged = False
            self.log("Locución automática cancelada: volvió el audio.")
            self._record_stat(
                "action_blocked",
                category="blocked",
                action=action,
                reason="audio_returned",
                automatic=True,
            )
            return
        state = self.engine.state
        if state is not AudioState.IDLE:
            if not self._pending_block_logged:
                if state is AudioState.COOLDOWN:
                    self._record_stat(
                        "cooldown_wait",
                        category="cooldown",
                        action=action,
                        reason="engine_cooldown",
                        automatic=True,
                    )
                else:
                    self._record_stat(
                        "action_blocked",
                        category="blocked",
                        action=action,
                        reason=f"engine_{state.value.lower()}",
                        automatic=True,
                    )
                self._pending_block_logged = True
            self._pending_auto_action = action
            self._pending_auto_timer.start(1000)
            return
        self._dispatch_action(action, automatic=True)
        self._pending_block_logged = False

    @staticmethod
    def _action_label(action: str) -> str:
        return {
            "time": "hora",
            "temperature": "temperatura",
            "humidity": "humedad",
            "bulletin": "boletín completo",
            "jingle1": "jingle 1",
            "jingle2": "jingle 2",
        }.get(action, action)

    def _on_monitor_toggled(self, enabled: bool) -> None:
        if self._loading_settings:
            return
        if enabled:
            if not self._start_monitor():
                with QSignalBlocker(self.monitor_toggle):
                    self.monitor_toggle.setChecked(False)
                return
        else:
            self.monitor.stop()
            self._pending_auto_timer.stop()
            self._pending_auto_action = None
            self.monitor_state_label.setText("Monitor apagado")
            self._last_silence_at = None
        self.config["monitor_audio"] = enabled
        self._persist_config_safely()

    def _start_monitor(self) -> bool:
        try:
            policy = self._manual_policy()
            self.monitor.configure(
                policy.silence_threshold_dbfs,
                policy.hold_seconds,
            )
            source = self.monitor.start()
        except (OSError, RuntimeError, ValueError) as error:
            self.log(f"No se pudo iniciar el monitor de salida: {error}")
            QMessageBox.warning(self, "Monitor de audio", str(error))
            return False
        with QSignalBlocker(self.monitor_toggle):
            self.monitor_toggle.setChecked(True)
        self.config["monitor_audio"] = True
        self.monitor_state_label.setText(f"Monitoreando {source}")
        self.log(f"Monitoreo de salida iniciado: {source}")
        self._persist_config_safely()
        return True

    def _disable_monitor_controls(self) -> None:
        self.monitor.stop()
        with QSignalBlocker(self.monitor_toggle):
            self.monitor_toggle.setChecked(False)
        with QSignalBlocker(self.auto_finish_toggle):
            self.auto_finish_toggle.setChecked(False)
        self.config["monitor_audio"] = False
        self.config["auto_finish_enabled"] = False
        self._pending_auto_timer.stop()
        self._pending_auto_action = None
        self._persist_config_safely()

    def _on_auto_finish_toggled(self, enabled: bool) -> None:
        if self._loading_settings:
            return
        if enabled and not self.monitor.running and not self._start_monitor():
            with QSignalBlocker(self.auto_finish_toggle):
                self.auto_finish_toggle.setChecked(False)
            return
        if not enabled:
            self._pending_auto_timer.stop()
            self._pending_auto_action = None
        self.config["auto_finish_enabled"] = enabled
        self._persist_config_safely()

    def _on_ai_toggled(self, enabled: bool) -> None:
        if self._loading_settings:
            return
        self.ai.set_enabled(enabled)
        self.ai_auto_execute.setEnabled(enabled)
        self.ai_apply_parameters.setEnabled(enabled)
        self._last_ai_policy_signature = None
        if self.monitor.running:
            policy = self._manual_policy()
            self.monitor.configure(
                policy.silence_threshold_dbfs,
                policy.hold_seconds,
            )
        self.config["adaptive_ai_enabled"] = enabled
        self._persist_config_safely()
        self.log(
            "IA Adaptativa activada; aprendizaje local habilitado."
            if enabled
            else "IA Adaptativa apagada; se usan los valores manuales."
        )
        self._update_status_indicators()

    def _on_ai_auto_execute_toggled(self, enabled: bool) -> None:
        if self._loading_settings:
            return
        self.config["adaptive_ai_auto_execute"] = enabled
        self._persist_config_safely()

    def _on_ai_apply_parameters_toggled(self, enabled: bool) -> None:
        if self._loading_settings:
            return
        self.config["adaptive_ai_apply_parameters"] = enabled
        self._last_ai_policy_signature = None
        self._persist_config_safely()
        if self.ai.enabled:
            self._manual_policy()

    def _record_ai_like(self) -> None:
        self._record_ai_feedback(liked=True)

    def _record_ai_dislike(self) -> None:
        self._record_ai_feedback(liked=False)

    def _record_ai_feedback(self, *, liked: bool) -> None:
        if not self.ai.enabled:
            QMessageBox.information(
                self,
                "Aprendizaje IA",
                "Activa la IA Adaptativa para registrar esta valoración.",
            )
            return
        action = self._feedback_action
        if not action:
            QMessageBox.information(
                self,
                "Aprendizaje IA",
                "Todavía no hay una locución reciente para valorar.",
            )
            return
        if self._feedback_recorded:
            QMessageBox.information(
                self,
                "Aprendizaje IA",
                "Esta locución ya recibió una valoración; no se aplicó otra recompensa.",
            )
            return
        try:
            record_feedback = self.ai.record_like if liked else self.ai.record_dislike
            record_feedback(action, datetime.now().hour, self._feedback_songs)
        except (OSError, RuntimeError, ValueError) as error:
            self.log(f"No se pudo registrar la valoración IA: {error}")
            return
        self._feedback_recorded = True
        label = self._action_label(action)
        if liked:
            self.log(f"Locución '{label}' marcada como útil.")
            self.ai_suggestion_label.setText(
                f"Valoración positiva aplicada: {label}. " + self.ai.daily_summary()
            )
        else:
            self.log(f"Locución '{label}' marcada como no deseada.")
            self.ai_suggestion_label.setText(
                f"Penalización aplicada: {label}. " + self.ai.daily_summary()
            )

    def _reset_ai_memory(self) -> None:
        answer = QMessageBox.question(
            self,
            "Reiniciar aprendizaje",
            "¿Borrar ai_memory.json y reiniciar la memoria adaptativa?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer is not QMessageBox.StandardButton.Yes:
            return
        try:
            self.ai.reset()
        except OSError as error:
            self.log(f"No se pudo reiniciar la memoria IA: {error}")
            QMessageBox.warning(self, "Memoria IA", str(error))
            return
        self.ai_suggestion_label.setText("Memoria local de IA reiniciada.")
        self._record_stat("ai_reset")
        self.log("Memoria de aprendizaje reiniciada.")

    def _update_timer(self, now: datetime) -> None:
        mode = self.timer_mode.currentData()
        if mode == "off":
            self.countdown_label.setText("Programador desactivado")
            return
        interval = 60 if mode == "hourly" else 30 if mode == "half_hour" else self.timer_interval.value()
        minute_of_day = now.hour * 60 + now.minute
        next_minute = ((minute_of_day // interval) + 1) * interval
        next_time = now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(
            minutes=next_minute
        )
        seconds_left = max(0, int((next_time - now).total_seconds()))
        self.countdown_label.setText(
            f"Próximo disparo en {seconds_left // 60:02d}:{seconds_left % 60:02d}"
        )
        should_fire = now.minute % interval == 0 and now.second < 2
        fire_key = now.strftime("%Y-%m-%d %H:%M")
        if should_fire and self._last_timer_fire != fire_key:
            self._last_timer_fire = fire_key
            if (
                self._last_hour_action_at is not None
                and time.monotonic() - self._last_hour_action_at < 55 * 60
            ):
                remaining = 55 * 60 - (time.monotonic() - self._last_hour_action_at)
                self.log(
                    f"Programador pospuesto: faltan {int(remaining // 60)} min "
                    "para repetir una locución horaria."
                )
                return
            self.log(f"Programador: boletín automático ({mode}).")
            self._dispatch_action("bulletin", automatic=True)

    def _output_dir(self) -> Path:
        value = Path(self.output_edit.text().strip() or "output").expanduser()
        return value if value.is_absolute() else self.audio_root / value

    def _background_path(self) -> Path | None:
        return _resolved_path(self.music_edit.text(), self.audio_root)

    def _choose_audio_root(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self, "Elegir carpeta que contiene Time/Temperature/Humidity", str(self.audio_root)
        )
        if selected:
            self.audio_root_edit.setText(selected)

    def _choose_output_dir(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self, "Carpeta de exportación", str(self._output_dir())
        )
        if selected:
            self.output_edit.setText(selected)

    def _choose_music(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Elegir cortina musical",
            str(self.audio_root),
            "Audio (*.mp3 *.wav *.ogg *.flac)",
        )
        if selected:
            self.music_edit.setText(selected)

    def _choose_jingle(self, index: int) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            f"Elegir clip rápido {index + 1}",
            str(self.audio_root),
            "Audio (*.mp3 *.wav *.ogg *.flac)",
        )
        if not selected:
            return
        clips = list(self.config["quick_clips"])
        clips[index] = selected
        self.config["quick_clips"] = clips
        self._set_jingle_label(index, selected)
        self._persist_config_safely()

    def _set_jingle_label(self, index: int, value: str) -> None:
        path = _resolved_path(value, self.audio_root)
        self.jingle_path_labels[index].setText(
            path.name if path is not None else "Sin configurar"
        )

    def _change_audio_device(self) -> None:
        if self._loading_settings:
            return
        device = str(self.device_combo.currentData() or "")
        try:
            self.engine.set_output_device(device)
        except (pygame.error, RuntimeError) as error:
            self.log(f"No se pudo cambiar el dispositivo de audio: {error}")
            QMessageBox.warning(self, "Dispositivo de audio", str(error))
            return
        self.config["audio_device"] = device
        self._persist_config_safely()

    def _persist_timer_settings(self) -> None:
        if self._loading_settings:
            return
        self.config["timer_mode"] = str(self.timer_mode.currentData())
        self.config["timer_interval_minutes"] = self.timer_interval.value()
        self._persist_config_safely()
        self._update_status_indicators()

    def save_settings(self) -> None:
        configured_root = self.audio_root_edit.text().strip()
        new_root = resolve_audio_root(
            configured_root,
            ROOT,
            audio_dirs=self.config["audio_dirs"],
        )
        if configured_root and not all(
            (new_root / path).is_dir() for path in self.config["audio_dirs"].values()
        ):
            QMessageBox.warning(
                self,
                "Carpeta de audios",
                "La carpeta elegida debe contener Time, Temperature y Humidity.",
            )
            return
        if new_root != self.audio_root:
            if self.engine.state is not AudioState.IDLE:
                QMessageBox.warning(
                    self, "Carpeta de audios", "Detén la locución antes de cambiar la carpeta."
                )
                return
            self.engine.close()
            self.audio_root = new_root
            self.engine = self._create_engine()
            self.audio_root_detected.setText(f"Usando: {self.audio_root}")
            for index, value in enumerate(self.config["quick_clips"]):
                self._set_jingle_label(index, str(value))

        self.config.update(
            {
                "audio_root": configured_root,
                "output_dir": self.output_edit.text().strip() or "output",
                "city": self.city_edit.text().strip(),
                "latitude": self.latitude_spin.value(),
                "longitude": self.longitude_spin.value(),
                "background_music": self.music_edit.text().strip(),
                "use_background_music": self.music_enabled.isChecked(),
                "pause_ms": self.pause_spin.value(),
                "voice_volume": self.voice_volume.value(),
                "music_volume": self.music_volume.value(),
                "silence_threshold_dbfs": self.silence_threshold.value(),
                "silence_hold_seconds": self.silence_hold.value(),
                "silence_wait_seconds": self.silence_wait.value(),
                "auto_cooldown_seconds": self.auto_cooldown.value(),
                "auto_finish_action": str(self.auto_action_combo.currentData()),
                "timer_mode": str(self.timer_mode.currentData()),
                "timer_interval_minutes": self.timer_interval.value(),
                "audio_device": str(self.device_combo.currentData() or ""),
                "monitor_audio": self.monitor_toggle.isChecked(),
                "adaptive_ai_enabled": self.ai_toggle.isChecked(),
                "adaptive_ai_apply_parameters": self.ai_apply_parameters.isChecked(),
                "adaptive_ai_auto_execute": self.ai_auto_execute.isChecked(),
                "adaptive_ai_conservative": self.ai_conservative.isChecked(),
                "adaptive_ai_max_per_hour": self.ai_max_per_hour.value(),
                "adaptive_ai_min_spacing_minutes": self.ai_min_spacing.value(),
                "auto_finish_enabled": self.auto_finish_toggle.isChecked(),
            }
        )
        try:
            self._persist_config()
        except OSError as error:
            self.log(f"No se pudo guardar config.json: {error}")
            QMessageBox.critical(self, "Error de configuración", str(error))
            return
        policy = self._manual_policy()
        if self.ai.enabled:
            try:
                self.ai.record_manual_preferences(
                    self.silence_threshold.value(),
                    self.silence_hold.value(),
                    self.silence_wait.value(),
                    self.auto_cooldown.value(),
                )
                self.ai.configure_scheduling(
                    self.ai_max_per_hour.value(),
                    self.ai_min_spacing.value(),
                    self.ai_conservative.isChecked(),
                )
            except (OSError, RuntimeError, ValueError) as error:
                self.log(f"No se pudo guardar las preferencias manuales: {error}")
        if self.monitor.running:
            self.monitor.configure(
                policy.silence_threshold_dbfs, policy.hold_seconds
            )
        self.log("Preferencias guardadas.")
        self._last_export_signature = None
        self._next_weather_refresh = datetime.min
        self.refresh_weather()
        self._export_current(force=True)

    def _persist_config(self) -> None:
        temporary = CONFIG_PATH.with_name(f".{CONFIG_PATH.name}.{uuid4().hex}.tmp")
        try:
            temporary.write_text(
                json.dumps(self.config, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            temporary.replace(CONFIG_PATH)
        finally:
            temporary.unlink(missing_ok=True)

    def _persist_config_safely(self) -> None:
        try:
            self._persist_config()
        except OSError as error:
            self.log(f"No se pudo guardar config.json: {error}")
            QMessageBox.warning(self, "Error de configuración", str(error))

    def closeEvent(self, event) -> None:
        self._pending_auto_timer.stop()
        self.monitor.stop()
        if self._weather_thread is not None and self._weather_thread.isRunning():
            self._weather_thread.quit()
            self._weather_thread.wait(9000)
        self.engine.close()
        self._record_stat("session_end")
        event.accept()


def _set_application_font(app: QApplication) -> None:
    families = set(QFontDatabase.families())
    family = next(
        (name for name in ("Noto Sans", "DejaVu Sans", "Liberation Sans") if name in families),
        QFont().defaultFamily(),
    )
    app.setFont(QFont(family, 10))


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("radio-voz")
    app.setApplicationDisplayName("Radio Voz")
    app.setDesktopFileName("radio-voz")
    app.setWindowIcon(QIcon(str(ROOT / "assets" / "radio-voz.svg")))
    _set_application_font(app)
    try:
        window = RadioAnnouncer()
    except (OSError, RuntimeError, KeyError, ValueError, pygame.error) as error:
        QMessageBox.critical(None, "No se pudo iniciar Radio Voz", str(error))
        return 1
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
