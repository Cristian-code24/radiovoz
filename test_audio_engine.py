from __future__ import annotations

import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from audio_engine import (
    AudioCatalog,
    AudioEngine,
    AudioState,
    discover_numeric_clips,
    discover_time_files,
    round_spoken_value,
    select_nearest_clip,
    select_time_names,
)


class AudioSelectionTests(unittest.TestCase):
    def test_on_the_hour_uses_closed_variant(self) -> None:
        names = {"HRS00.mp3", "HRS00_O.mp3"}
        self.assertEqual(select_time_names(0, 0, names), ("HRS00_O.mp3",))

    def test_minute_clips_are_joined_without_extra_connector(self) -> None:
        names = {"HRS13.mp3", "MIN07.mp3", "HRS13.,,,mp3.mp3"}
        self.assertEqual(select_time_names(13, 7, names), ("HRS13.mp3", "MIN07.mp3"))
        self.assertEqual(discover_time_files(names), frozenset({"HRS13.mp3", "MIN07.mp3"}))

    def test_missing_on_the_hour_variant_falls_back_to_base_hour(self) -> None:
        self.assertEqual(select_time_names(1, 0, {"HRS01.mp3"}), ("HRS01.mp3",))

    def test_temperature_uses_nearest_existing_clip_when_value_is_missing(self) -> None:
        clips = discover_numeric_clips(
            {"TMP002.mp3", "TMP004.mp3", "TMP003.,,,mp3.mp3", "TMPN2.mp3"},
            "temperature",
        )
        self.assertEqual(clips, ((-2, "TMPN2.mp3"), (2, "TMP002.mp3"), (4, "TMP004.mp3")))
        choice = select_nearest_clip(3, clips)
        self.assertEqual((choice.requested, choice.selected, choice.filename), (3, 2, "TMP002.mp3"))

    def test_humidity_is_clamped_by_caller_and_uses_nearest_available(self) -> None:
        clips = discover_numeric_clips({"HUM099.mp3", "HUM100.mp3", "HUM101.mp3"}, "humidity")
        self.assertEqual(clips, ((99, "HUM099.mp3"), (100, "HUM100.mp3")))
        self.assertEqual(select_nearest_clip(101, clips).filename, "HUM100.mp3")

    def test_rounding_is_half_away_from_zero(self) -> None:
        self.assertEqual(round_spoken_value(2.5), 3)
        self.assertEqual(round_spoken_value(-1.5), -2)

    def test_invalid_times_and_non_finite_weather_values_fail_explicitly(self) -> None:
        with self.assertRaises(ValueError):
            select_time_names(24, 0, {"HRS00_O.mp3"})
        with self.assertRaises(ValueError):
            round_spoken_value(float("nan"))


class CatalogTests(unittest.TestCase):
    def test_catalog_scans_valid_files_and_ignores_corrupt_names(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for directory in ("Time", "Temperature", "Humidity"):
                (root / directory).mkdir()
            for filename in ("HRS13.mp3", "HRS13.,,,mp3.mp3", "MIN07.mp3"):
                (root / "Time" / filename).touch()
            for filename in ("TMP002.mp3", "TMP003.,,,mp3.mp3"):
                (root / "Temperature" / filename).touch()
            (root / "Humidity" / "HUM050.mp3").touch()

            catalog = AudioCatalog.scan(
                {name.lower(): root / name for name in ("Time", "Temperature", "Humidity")}
            )

        self.assertEqual(
            catalog.time_files,
            frozenset({"HRS13.mp3", "MIN07.mp3"}),
        )
        self.assertEqual(catalog.temperatures, ((2, "TMP002.mp3"),))
        self.assertEqual(catalog.humidities, ((50, "HUM050.mp3"),))


class EngineStateTests(unittest.TestCase):
    def test_engine_starts_idle_and_missing_time_clip_is_reported(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("Time", "Temperature", "Humidity"):
                (root / name).mkdir()
            (root / "Time" / "HRS00_O.mp3").touch()
            engine = AudioEngine(
                root,
                {"time": "Time", "temperature": "Temperature", "humidity": "Humidity"},
            )

            self.assertIs(engine.state, AudioState.IDLE)
            self.assertEqual(engine.time_clips(datetime(2026, 1, 1, 0, 0))[0].name, "HRS00_O.mp3")

    def test_exports_are_debounced_and_enter_cooldown_before_next_build(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("Time", "Temperature", "Humidity"):
                (root / name).mkdir()
            engine = AudioEngine(
                root,
                {"time": "Time", "temperature": "Temperature", "humidity": "Humidity"},
                debounce_ms=0,
                cooldown_ms=1000,
            )
            destination = root / "output" / "hora_actual.mp3"

            def fake_render(*args: object) -> None:
                destination = args[1]
                if not isinstance(destination, Path):
                    raise TypeError("El destino de prueba debe ser Path.")
                destination.write_bytes(b"encoded audio")

            with patch.object(engine, "_render_raw", side_effect=fake_render):
                self.assertTrue(engine.export_files({destination: [[Path("unused.mp3")]]}))
                self.assertEqual(destination.read_bytes(), b"encoded audio")
                self.assertIs(engine.state, AudioState.COOLDOWN)
                self.assertFalse(engine.export_files({destination: [[Path("unused.mp3")]]}))

                with engine._state_lock:
                    engine._cooldown_until = 0
                self.assertIs(engine.tick(), AudioState.IDLE)
                self.assertTrue(engine.export_files({destination: [[Path("unused.mp3")]]}))

    def test_rapid_time_click_restarts_loaded_announcement_without_rebuilding(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("Time", "Temperature", "Humidity"):
                (root / name).mkdir()
            engine = AudioEngine(
                root,
                {"time": "Time", "temperature": "Temperature", "humidity": "Humidity"},
            )
            sections = [[root / "Time" / "HRS12.mp3", root / "Time" / "MIN34.mp3"]]
            engine._playback_key = engine._make_playback_key(sections, 0, 1, None, 0.18)
            engine._state = AudioState.PLAYING

            with (
                patch("audio_engine.pygame.mixer.get_init", return_value=True),
                patch("audio_engine.pygame.mixer.music.get_busy", return_value=True),
                patch("audio_engine.pygame.mixer.music.stop") as stop,
                patch("audio_engine.pygame.mixer.music.play") as play,
                patch.object(engine, "_render_raw") as render,
            ):
                self.assertTrue(engine.play(sections, restart_if_busy=True))
                stop.assert_called_once_with()
                play.assert_called_once_with()
                render.assert_not_called()
                self.assertIs(engine.state, AudioState.PLAYING)


if __name__ == "__main__":
    unittest.main()
