from __future__ import annotations

import math
import platform
import queue
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass

from audio_rms import pcm16le_dbfs


@dataclass(frozen=True)
class AudioMonitorEvent:
    kind: str
    dbfs: float | None = None
    silence_seconds: float = 0.0
    message: str = ""

class AudioMonitor:
    """Read the PulseAudio/PipeWire monitor source without opening an output device."""

    sample_rate = 16000
    frame_seconds = 0.1

    def __init__(
        self,
        threshold_dbfs: float = -48.0,
        silence_hold_seconds: float = 2.0,
    ) -> None:
        self.threshold_dbfs = threshold_dbfs
        self.silence_hold_seconds = max(0.25, silence_hold_seconds)
        self._events: queue.Queue[AudioMonitorEvent] = queue.Queue(maxsize=256)
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._process: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None
        self._source_name = ""
        self._current_dbfs = -90.0
        self._quiet = False

    @property
    def running(self) -> bool:
        return (
            self._process is not None
            and self._process.poll() is None
            and self._thread is not None
            and self._thread.is_alive()
        )

    @property
    def source_name(self) -> str:
        return self._source_name

    @property
    def current_dbfs(self) -> float:
        with self._lock:
            return self._current_dbfs

    @property
    def is_quiet(self) -> bool:
        with self._lock:
            return self._quiet

    def configure(self, threshold_dbfs: float, silence_hold_seconds: float) -> None:
        if not math.isfinite(threshold_dbfs):
            raise ValueError("El umbral de silencio debe ser finito.")
        if not math.isfinite(silence_hold_seconds) or silence_hold_seconds <= 0:
            raise ValueError("La espera de silencio debe ser mayor que cero.")
        with self._lock:
            self.threshold_dbfs = min(-10.0, max(-90.0, threshold_dbfs))
            self.silence_hold_seconds = min(30.0, max(0.25, silence_hold_seconds))

    def start(self) -> str:
        if platform.system() != "Linux":
            raise RuntimeError("El monitoreo de salida Mixxx está disponible en Linux.")
        if self.running:
            return self._source_name
        pactl = shutil.which("pactl")
        parec = shutil.which("parec")
        if pactl is None or parec is None:
            raise RuntimeError(
                "Faltan pactl/parec. Instala pulseaudio-utils y verifica PulseAudio "
                "o pipewire-pulse."
            )
        try:
            sink_result = subprocess.run(
                [pactl, "get-default-sink"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("PulseAudio/PipeWire no respondió al consultar la salida.") from error
        if sink_result.returncode:
            detail = sink_result.stderr.strip() or "No se pudo consultar la salida predeterminada."
            raise RuntimeError(detail)
        sink_name = sink_result.stdout.strip()
        if not sink_name:
            raise RuntimeError("PulseAudio/PipeWire no informó una salida predeterminada.")

        try:
            sources_result = subprocess.run(
                [pactl, "list", "short", "sources"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("PulseAudio/PipeWire no respondió al consultar las fuentes.") from error
        if sources_result.returncode:
            detail = sources_result.stderr.strip() or "No se pudieron consultar las fuentes de audio."
            raise RuntimeError(detail)
        source_names = [
            line.split()[1]
            for line in sources_result.stdout.splitlines()
            if len(line.split()) >= 2
        ]
        preferred = f"{sink_name}.monitor"
        if preferred in source_names:
            source = preferred
        else:
            monitors = [name for name in source_names if name.endswith(".monitor")]
            if not monitors:
                raise RuntimeError(
                    "No se encontró una fuente monitor. Comprueba el servidor de audio "
                    "PulseAudio/PipeWire."
                )
            source = monitors[0]

        self._stop_event.clear()
        self._process = subprocess.Popen(
            [
                parec,
                "--raw",
                f"--device={source}",
                "--format=s16le",
                f"--rate={self.sample_rate}",
                "--channels=1",
                "--latency-msec=100",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        self._source_name = source
        self._thread = threading.Thread(
            target=self._read_audio,
            name="radio-voz-audio-monitor",
            daemon=True,
        )
        self._thread.start()
        self._push(AudioMonitorEvent("status", message=f"Monitoreando {source}"))
        return source

    def _read_audio(self) -> None:
        process = self._process
        if process is None or process.stdout is None:
            self._push(AudioMonitorEvent("error", message="No se abrió el flujo de audio."))
            return
        frame_bytes = int(self.sample_rate * self.frame_seconds) * 2
        quiet_since: float | None = None
        has_seen_audio = False
        quiet_reported = False
        while not self._stop_event.is_set():
            try:
                raw = process.stdout.read(frame_bytes)
            except (OSError, ValueError) as error:
                if not self._stop_event.is_set():
                    self._push(AudioMonitorEvent("error", message=f"Falló la captura de salida: {error}"))
                break
            if not raw:
                if not self._stop_event.is_set():
                    code = process.poll()
                    self._push(
                        AudioMonitorEvent(
                            "error",
                            message=f"El monitor de audio terminó inesperadamente (código {code}).",
                        )
                    )
                break
            dbfs = pcm16le_dbfs(raw)
            now = time.monotonic()
            with self._lock:
                threshold = self.threshold_dbfs
                hold_seconds = self.silence_hold_seconds
                self._current_dbfs = dbfs
            self._push(AudioMonitorEvent("level", dbfs=dbfs))

            if dbfs >= threshold + 3.0:
                has_seen_audio = True
                quiet_since = None
                if quiet_reported:
                    quiet_reported = False
                    with self._lock:
                        self._quiet = False
                    self._push(AudioMonitorEvent("activity", dbfs=dbfs))
                continue
            if not has_seen_audio:
                continue
            if quiet_reported:
                continue
            if dbfs >= threshold:
                quiet_since = None
                continue
            if quiet_since is None:
                quiet_since = now
            elapsed = now - quiet_since
            if not quiet_reported and elapsed >= hold_seconds:
                quiet_reported = True
                with self._lock:
                    self._quiet = True
                self._push(
                    AudioMonitorEvent("silence", dbfs=dbfs, silence_seconds=elapsed)
                )

    def drain_events(self, limit: int = 128) -> list[AudioMonitorEvent]:
        events: list[AudioMonitorEvent] = []
        for _ in range(max(0, limit)):
            try:
                events.append(self._events.get_nowait())
            except queue.Empty:
                break
        return events

    def _push(self, event: AudioMonitorEvent) -> None:
        try:
            self._events.put_nowait(event)
        except queue.Full:
            try:
                self._events.get_nowait()
            except queue.Empty:
                return
            self._events.put_nowait(event)

    def stop(self) -> None:
        self._stop_event.set()
        process = self._process
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2)
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2)
        self._process = None
        self._thread = None
        with self._lock:
            self._quiet = False
        self._push(AudioMonitorEvent("status", message="Monitor detenido"))
