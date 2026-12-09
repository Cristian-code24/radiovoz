from __future__ import annotations

import math
import re
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from enum import Enum
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import imageio_ffmpeg
import pygame


_HOUR_RE = re.compile(r"HRS(?P<hour>\d{2})(?P<on_hour>_O)?\.mp3")
_MINUTE_RE = re.compile(r"MIN(?P<minute>\d{2})\.mp3")
_TEMPERATURE_RE = re.compile(
    r"TMP(?:(?P<positive>\d{3})|N(?P<negative>[1-9]|10))\.mp3"
)
_HUMIDITY_RE = re.compile(r"HUM(?P<value>\d{3})\.mp3")
_AUDIO_FADE_SECONDS = 0.012


class AudioState(str, Enum):
    IDLE = "IDLE"
    BUILDING = "BUILDING"
    PLAYING = "PLAYING"
    COOLDOWN = "COOLDOWN"


@dataclass(frozen=True)
class ClipChoice:
    requested: int
    selected: int
    filename: str

    @property
    def used_fallback(self) -> bool:
        return self.requested != self.selected


@dataclass(frozen=True)
class AudioCatalog:
    time_files: frozenset[str]
    temperatures: tuple[tuple[int, str], ...]
    humidities: tuple[tuple[int, str], ...]

    @classmethod
    def scan(cls, audio_dirs: Mapping[str, Path]) -> AudioCatalog:
        time_files = discover_time_files(_filenames(audio_dirs["time"]))
        temperatures = discover_numeric_clips(
            _filenames(audio_dirs["temperature"]), "temperature"
        )
        humidities = discover_numeric_clips(
            _filenames(audio_dirs["humidity"]), "humidity"
        )
        return cls(frozenset(time_files), temperatures, humidities)


def _filenames(directory: Path) -> tuple[str, ...]:
    try:
        return tuple(path.name for path in directory.iterdir() if path.is_file())
    except FileNotFoundError:
        return ()


def _integer_in_range(value: int, minimum: int, maximum: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} debe ser un entero.")
    if not minimum <= value <= maximum:
        raise ValueError(f"{label} debe estar entre {minimum} y {maximum}.")
    return value


def discover_time_files(filenames: Iterable[str]) -> frozenset[str]:
    valid: set[str] = set()
    for filename in filenames:
        hour_match = _HOUR_RE.fullmatch(filename)
        if hour_match is not None and int(hour_match.group("hour")) <= 23:
            valid.add(filename)
            continue
        minute_match = _MINUTE_RE.fullmatch(filename)
        if minute_match is not None and 1 <= int(minute_match.group("minute")) <= 59:
            valid.add(filename)
    return frozenset(valid)


def select_time_names(hour: int, minute: int, available_names: Iterable[str]) -> tuple[str, ...]:
    """Map a 24-hour time to existing, strictly named speech clips."""
    hour = _integer_in_range(hour, 0, 23, "La hora")
    minute = _integer_in_range(minute, 0, 59, "El minuto")
    valid_names = discover_time_files(available_names)

    base_hour = f"HRS{hour:02d}.mp3"
    if minute == 0:
        on_hour = f"HRS{hour:02d}_O.mp3"
        if on_hour in valid_names:
            return (on_hour,)
        if base_hour in valid_names:
            return (base_hour,)
        raise FileNotFoundError(f"Falta la locución de la hora {hour:02d}.")

    minute_clip = f"MIN{minute:02d}.mp3"
    missing = [name for name in (base_hour, minute_clip) if name not in valid_names]
    if missing:
        raise FileNotFoundError(f"Faltan clips exactos para la hora: {', '.join(missing)}.")
    return base_hour, minute_clip


def discover_numeric_clips(
    filenames: Iterable[str], category: str
) -> tuple[tuple[int, str], ...]:
    """Return only in-range, canonical clip names, sorted by numeric value."""
    pattern, minimum, maximum = {
        "temperature": (_TEMPERATURE_RE, -10, 50),
        "humidity": (_HUMIDITY_RE, 0, 100),
    }[category]
    values: dict[int, str] = {}
    for filename in filenames:
        match = pattern.fullmatch(filename)
        if match is None:
            continue
        if category == "temperature":
            positive = match.group("positive")
            value = int(positive) if positive is not None else -int(match.group("negative"))
        else:
            value = int(match.group("value"))
        if minimum <= value <= maximum:
            values.setdefault(value, filename)
    return tuple(sorted(values.items()))


def round_spoken_value(value: float) -> int:
    """Round halves away from zero; unlike built-in round, this is deterministic."""
    numeric = Decimal(str(value))
    if not numeric.is_finite():
        raise ValueError("El valor meteorológico debe ser finito.")
    return int(numeric.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def select_nearest_clip(value: float, candidates: Sequence[tuple[int, str]]) -> ClipChoice:
    """Choose argmin |value - clip_value|; ties always choose the lower clip value."""
    requested = round_spoken_value(value)
    if not candidates:
        raise FileNotFoundError("No hay clips válidos para el valor solicitado.")
    selected, filename = min(
        candidates,
        key=lambda candidate: (abs(candidate[0] - requested), candidate[0], candidate[1]),
    )
    return ClipChoice(requested, selected, filename)


class AudioEngine:
    _TRANSITIONS = {
        AudioState.IDLE: {AudioState.BUILDING, AudioState.PLAYING},
        AudioState.BUILDING: {AudioState.PLAYING, AudioState.COOLDOWN},
        AudioState.PLAYING: {AudioState.COOLDOWN},
        AudioState.COOLDOWN: {AudioState.IDLE, AudioState.PLAYING},
    }

    def __init__(
        self,
        project_dir: Path,
        audio_dirs: Mapping[str, str],
        ffmpeg: str | None = None,
        debounce_ms: int = 700,
        cooldown_ms: int = 350,
    ) -> None:
        self.project_dir = project_dir.resolve()
        self.audio_dirs = {
            key: (self.project_dir / value).resolve() for key, value in audio_dirs.items()
        }
        self.ffmpeg = ffmpeg or imageio_ffmpeg.get_ffmpeg_exe()
        self.debounce_seconds = max(0, debounce_ms) / 1000
        self.cooldown_seconds = max(0, cooldown_ms) / 1000
        self.catalog = AudioCatalog.scan(self.audio_dirs)
        self._state = AudioState.IDLE
        self._state_lock = threading.RLock()
        self._last_request_at = float("-inf")
        self._cooldown_until = 0.0
        self._mixer_device = ""
        self._temporary_playbacks: set[Path] = set()
        self._playback_key: tuple[object, ...] | None = None
        self.last_playback_restarted = False

    @property
    def state(self) -> AudioState:
        with self._state_lock:
            self._advance_state_locked()
            return self._state

    @staticmethod
    def available_devices() -> list[str]:
        try:
            from pygame._sdl2.audio import get_audio_device_names

            return list(get_audio_device_names(False))
        except (ImportError, RuntimeError, pygame.error):
            return []

    def time_clips(
        self, moment: datetime, notify: Callable[[str], None] | None = None
    ) -> list[Path]:
        selected = select_time_names(
            moment.hour, moment.minute, self.catalog.time_files
        )
        if moment.minute == 0 and selected[0] != f"HRS{moment.hour:02d}_O.mp3":
            if notify is not None:
                notify(f"Falta HRS{moment.hour:02d}_O.mp3; se usará la locución base.")
        return [self.audio_dirs["time"] / filename for filename in selected]

    def temperature_clip(
        self, temperature_c: float, notify: Callable[[str], None] | None = None
    ) -> Path:
        choice = select_nearest_clip(temperature_c, self.catalog.temperatures)
        if choice.used_fallback:
            if notify is not None:
                notify(
                    f"Falta el clip para {choice.requested} °C; "
                    f"se usará {choice.selected} °C."
                )
        return self.audio_dirs["temperature"] / choice.filename

    def humidity_clip(
        self, humidity_percent: float, notify: Callable[[str], None] | None = None
    ) -> Path:
        requested = min(100, max(0, round_spoken_value(humidity_percent)))
        choice = select_nearest_clip(requested, self.catalog.humidities)
        if choice.requested != choice.selected:
            if notify is not None:
                notify(
                    f"Falta el clip para {choice.requested}%; "
                    f"se usará {choice.selected}%."
                )
        return self.audio_dirs["humidity"] / choice.filename

    def _transition_locked(self, next_state: AudioState) -> None:
        if next_state not in self._TRANSITIONS[self._state]:
            raise RuntimeError(f"Transición de audio no permitida: {self._state} -> {next_state}")
        self._state = next_state

    def _advance_state_locked(self) -> None:
        now = time.monotonic()
        if self._state is AudioState.PLAYING:
            if not pygame.mixer.get_init() or not pygame.mixer.music.get_busy():
                self._transition_locked(AudioState.COOLDOWN)
                self._cooldown_until = now + self.cooldown_seconds
        if self._state is AudioState.COOLDOWN and now >= self._cooldown_until:
            self._transition_locked(AudioState.IDLE)

    def _begin_operation(self, bypass_debounce: bool = False) -> bool:
        with self._state_lock:
            self._advance_state_locked()
            now = time.monotonic()
            if self._state is not AudioState.IDLE:
                return False
            if not bypass_debounce and now - self._last_request_at < self.debounce_seconds:
                return False
            self._last_request_at = now
            self._transition_locked(AudioState.BUILDING)
            return True

    @staticmethod
    def _make_playback_key(
        sections: Sequence[Sequence[Path]],
        pause_ms: int,
        voice_volume: float,
        background_music: Path | None,
        music_volume: float,
    ) -> tuple[object, ...]:
        return (
            tuple(tuple(str(path.resolve()) for path in section) for section in sections),
            pause_ms,
            _normalized_volume(voice_volume),
            str(background_music.resolve()) if background_music is not None else None,
            _normalized_volume(music_volume),
        )

    def _enter_cooldown(self) -> None:
        with self._state_lock:
            if self._state in (AudioState.BUILDING, AudioState.PLAYING):
                self._transition_locked(AudioState.COOLDOWN)
                self._cooldown_until = max(
                    time.monotonic() + self.cooldown_seconds,
                    self._last_request_at + self.debounce_seconds,
                )

    def render(
        self,
        sections: Sequence[Sequence[Path]],
        destination: Path,
        pause_ms: int = 0,
        voice_volume: float = 1.0,
        background_music: Path | None = None,
        music_volume: float = 0.18,
    ) -> Path:
        self._render_raw(
            sections,
            destination,
            pause_ms,
            voice_volume,
            background_music,
            music_volume,
        )
        return destination

    def export_files(
        self,
        exports: Mapping[Path, Sequence[Sequence[Path]]],
        pause_ms: int = 0,
        voice_volume: float = 1.0,
        music_for: Path | None = None,
        music_volume: float = 0.18,
    ) -> bool:
        if not exports or not self._begin_operation():
            return False
        staged: list[tuple[Path, Path]] = []
        try:
            for destination, sections in exports.items():
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_name(
                    f".{destination.stem}.{uuid.uuid4().hex}.stage.mp3"
                )
                self._render_raw(
                    sections,
                    temporary,
                    pause_ms,
                    voice_volume,
                    music_for if destination.name == "boletin_actual.mp3" else None,
                    music_volume,
                )
                staged.append((temporary, destination))
            for temporary, destination in staged:
                temporary.replace(destination)
            return True
        finally:
            for temporary, _ in staged:
                temporary.unlink(missing_ok=True)
            self._enter_cooldown()

    def play(
        self,
        sections: Sequence[Sequence[Path]],
        pause_ms: int = 0,
        voice_volume: float = 1.0,
        background_music: Path | None = None,
        music_volume: float = 0.18,
        restart_if_busy: bool = False,
    ) -> bool:
        playback_key = self._make_playback_key(
            sections, pause_ms, voice_volume, background_music, music_volume
        )
        self.last_playback_restarted = False
        if restart_if_busy:
            with self._state_lock:
                self._advance_state_locked()
                if self._state is AudioState.BUILDING:
                    return False
                if (
                    playback_key == self._playback_key
                    and pygame.mixer.get_init()
                ):
                    if self._state in (AudioState.IDLE, AudioState.COOLDOWN):
                        self._transition_locked(AudioState.PLAYING)
                    pygame.mixer.music.stop()
                    pygame.mixer.music.play()
                    self._last_request_at = time.monotonic()
                    self.last_playback_restarted = True
                    return True
                if self._state is AudioState.PLAYING:
                    pygame.mixer.music.stop()
                    self._transition_locked(AudioState.COOLDOWN)
                if self._state is AudioState.COOLDOWN:
                    self._cooldown_until = time.monotonic()
                    self._advance_state_locked()
            if not self._begin_operation(bypass_debounce=True):
                return False
        elif not self._begin_operation():
            return False
        playback_path = Path(tempfile.gettempdir()) / f"radio-voice-{uuid.uuid4().hex}.mp3"
        succeeded = False
        try:
            self._render_raw(
                sections,
                playback_path,
                pause_ms,
                voice_volume,
                background_music,
                music_volume,
            )
            self._ensure_mixer()
            pygame.mixer.music.load(str(playback_path))
            pygame.mixer.music.play()
            self._temporary_playbacks.add(playback_path)
            with self._state_lock:
                self._transition_locked(AudioState.PLAYING)
                self._playback_key = playback_key
            succeeded = True
            return True
        finally:
            if not succeeded:
                playback_path.unlink(missing_ok=True)
                self._enter_cooldown()

    def stop(self) -> None:
        if pygame.mixer.get_init():
            pygame.mixer.music.stop()
        self._enter_cooldown()

    def tick(self) -> AudioState:
        with self._state_lock:
            self._advance_state_locked()
            return self._state

    def set_output_device(self, device: str) -> None:
        if self.state is not AudioState.IDLE:
            raise RuntimeError("Espera a que termine el audio antes de cambiar el dispositivo.")
        self._mixer_device = device
        if pygame.mixer.get_init():
            pygame.mixer.quit()
            self._ensure_mixer()

    def _ensure_mixer(self) -> None:
        if pygame.mixer.get_init():
            return
        options = {
            "frequency": 44100,
            "size": -16,
            "channels": 2,
            "buffer": 512,
        }
        if self._mixer_device:
            options["devicename"] = self._mixer_device
        pygame.mixer.init(**options)

    def _render_raw(
        self,
        sections: Sequence[Sequence[Path]],
        destination: Path,
        pause_ms: int,
        voice_volume: float,
        background_music: Path | None,
        music_volume: float,
    ) -> None:
        normalized_sections = [tuple(section) for section in sections if section]
        clips = [clip for section in normalized_sections for clip in section]
        if not clips:
            raise ValueError("No hay clips de audio para renderizar.")
        for clip in clips:
            if not clip.is_file():
                raise FileNotFoundError(f"No se encontró el clip requerido: {clip}")
        if background_music is not None and not background_music.is_file():
            raise FileNotFoundError(f"No se encontró la cortina musical: {background_music}")
        if pause_ms < 0:
            raise ValueError("La pausa no puede ser negativa.")

        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(
            f".{destination.stem}.{uuid.uuid4().hex}.tmp.mp3"
        )
        try:
            command = self._render_command(
                normalized_sections,
                temporary,
                pause_ms,
                voice_volume,
                background_music,
                music_volume,
            )
            result = subprocess.run(command, capture_output=True, text=True, check=False)
            if result.returncode:
                detail = result.stderr.strip() or f"FFmpeg terminó con código {result.returncode}."
                raise RuntimeError(f"No se pudo generar {destination.name}: {detail}")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)

    def _render_command(
        self,
        sections: Sequence[Sequence[Path]],
        destination: Path,
        pause_ms: int,
        voice_volume: float,
        background_music: Path | None,
        music_volume: float,
    ) -> list[str]:
        voice_gain = _normalized_volume(voice_volume)
        music_gain = _normalized_volume(music_volume)
        command = [self.ffmpeg, "-y", "-v", "error"]
        clips = [clip for section in sections for clip in section]
        for clip in clips:
            command.extend(["-i", str(clip)])

        filters: list[str] = []
        pieces: list[str] = []
        input_index = 0
        fade = f"{_AUDIO_FADE_SECONDS:.3f}"
        for section_index, section in enumerate(sections):
            for _ in section:
                label = f"clip{input_index}"
                filters.append(
                    f"[{input_index}:a]aresample=44100,"
                    "aformat=sample_fmts=fltp:channel_layouts=stereo,"
                    f"volume={voice_gain},afade=t=in:d={fade},"
                    f"areverse,afade=t=in:d={fade},areverse[{label}]"
                )
                pieces.append(f"[{label}]")
                input_index += 1
            if section_index < len(sections) - 1 and pause_ms:
                label = f"pause{section_index}"
                filters.append(
                    "anullsrc=channel_layout=stereo:sample_rate=44100,"
                    f"atrim=duration={pause_ms / 1000:.3f}[{label}]"
                )
                pieces.append(f"[{label}]")
        filters.append(
            f"{''.join(pieces)}concat=n={len(pieces)}:v=0:a=1[voice]"
        )
        output = "voice"

        if background_music is not None:
            command.extend(["-stream_loop", "-1", "-i", str(background_music)])
            music_index = input_index
            filters.extend(
                [
                    f"[{music_index}:a]aresample=44100,"
                    "aformat=sample_fmts=fltp:channel_layouts=stereo,"
                    f"volume={music_gain},afade=t=in:d=0.5[music]",
                    "[voice]asplit=2[voice_sc][voice_mix]",
                    "[music][voice_sc]sidechaincompress=threshold=0.025:ratio=8:"
                    "attack=20:release=350[ducked]",
                    "[ducked][voice_mix]amix=inputs=2:duration=shortest:"
                    "normalize=0,areverse,afade=t=in:d=0.15,areverse[mixed]",
                ]
            )
            output = "mixed"

        command.extend(
            [
                "-filter_complex",
                ";".join(filters),
                "-map",
                f"[{output}]",
                "-codec:a",
                "libmp3lame",
                "-q:a",
                "3",
                str(destination),
            ]
        )
        return command

    def close(self) -> None:
        self.stop()
        if pygame.mixer.get_init():
            pygame.mixer.quit()
        for path in self._temporary_playbacks:
            path.unlink(missing_ok=True)
        self._temporary_playbacks.clear()


def _normalized_volume(value: float) -> float:
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError("El volumen debe ser un número finito.")
    return min(1.0, max(0.0, numeric))
