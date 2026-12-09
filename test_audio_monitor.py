from __future__ import annotations

import array
import io
import itertools
import subprocess
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from audio_monitor import AudioMonitor, pcm16le_dbfs


class AudioMonitorTests(unittest.TestCase):
    def test_pcm_level_is_measured_in_dbfs(self) -> None:
        silence = array.array("h", [0] * 200).tobytes()
        full_scale = array.array("h", [32767] * 200).tobytes()
        self.assertEqual(pcm16le_dbfs(silence), -90.0)
        self.assertGreater(pcm16le_dbfs(full_scale), -0.01)

    def test_monitor_reports_clear_message_outside_linux(self) -> None:
        monitor = AudioMonitor()
        with patch("audio_monitor.platform.system", return_value="Windows"):
            with self.assertRaisesRegex(RuntimeError, "disponible en Linux"):
                monitor.start()

    def test_pactl_timeout_becomes_an_actionable_monitor_error(self) -> None:
        monitor = AudioMonitor()
        with (
            patch("audio_monitor.platform.system", return_value="Linux"),
            patch("audio_monitor.shutil.which", side_effect=["/usr/bin/pactl", "/usr/bin/parec"]),
            patch(
                "audio_monitor.subprocess.run",
                side_effect=subprocess.TimeoutExpired("pactl", 3),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "no respondió"):
                monitor.start()

    def test_monitor_reports_silence_then_activity_after_audio(self) -> None:
        monitor = AudioMonitor(threshold_dbfs=-45.0, silence_hold_seconds=0.25)
        frame_bytes = int(monitor.sample_rate * monitor.frame_seconds) * 2
        active = array.array("h", [10000] * (frame_bytes // 2)).tobytes()
        silence = bytes(frame_bytes)
        monitor._process = SimpleNamespace(
            stdout=io.BytesIO(active + silence * 5 + active),
            poll=lambda: 0,
        )
        ticks = itertools.count()
        with patch("audio_monitor.time.monotonic", side_effect=lambda: next(ticks) / 10):
            monitor._read_audio()

        kinds = [event.kind for event in monitor.drain_events()]
        self.assertIn("silence", kinds)
        self.assertIn("activity", kinds)
        self.assertFalse(monitor.is_quiet)

    def test_brief_audio_during_crossfade_resets_silence_hold(self) -> None:
        monitor = AudioMonitor(threshold_dbfs=-45.0, silence_hold_seconds=0.25)
        frame_bytes = int(monitor.sample_rate * monitor.frame_seconds) * 2
        active = array.array("h", [10000] * (frame_bytes // 2)).tobytes()
        silence = bytes(frame_bytes)
        monitor._process = SimpleNamespace(
            stdout=io.BytesIO(active + silence * 2 + active + silence * 2),
            poll=lambda: 0,
        )
        ticks = itertools.count()
        with patch("audio_monitor.time.monotonic", side_effect=lambda: next(ticks) / 10):
            monitor._read_audio()

        self.assertNotIn("silence", [event.kind for event in monitor.drain_events()])

    def test_audio_between_silence_and_activity_threshold_does_not_start_hold(self) -> None:
        monitor = AudioMonitor(threshold_dbfs=-48.0, silence_hold_seconds=0.25)
        frame_bytes = int(monitor.sample_rate * monitor.frame_seconds) * 2
        active = array.array("h", [10000] * (frame_bytes // 2)).tobytes()
        crossfade_level = array.array("h", [150] * (frame_bytes // 2)).tobytes()
        monitor._process = SimpleNamespace(
            stdout=io.BytesIO(active + crossfade_level * 5 + active),
            poll=lambda: 0,
        )
        ticks = itertools.count()
        with patch("audio_monitor.time.monotonic", side_effect=lambda: next(ticks) / 10):
            monitor._read_audio()

        self.assertNotIn("silence", [event.kind for event in monitor.drain_events()])


if __name__ == "__main__":
    unittest.main()
