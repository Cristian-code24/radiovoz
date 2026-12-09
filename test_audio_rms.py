from __future__ import annotations

import array
import unittest
from unittest.mock import patch

import audio_rms


class AudioRmsTests(unittest.TestCase):
    def test_dbfs_handles_empty_silence_full_scale_and_odd_byte(self) -> None:
        self.assertEqual(audio_rms.pcm16le_dbfs(b""), -90.0)
        silence = array.array("h", [0] * 64).tobytes()
        self.assertEqual(audio_rms.pcm16le_dbfs(silence), -90.0)
        full_scale = array.array("h", [32767] * 64).tobytes()
        self.assertGreater(audio_rms.pcm16le_dbfs(full_scale), -0.01)
        self.assertEqual(
            audio_rms.pcm16le_dbfs(silence + b"\x7f"),
            audio_rms.pcm16le_dbfs(silence),
        )

    def test_python_fallback_matches_native_or_default_path(self) -> None:
        samples = array.array("h", [-12000, -500, 3000, 17000] * 40).tobytes()
        expected = audio_rms.pcm16le_dbfs(samples)
        with patch.object(audio_rms, "_NATIVE_LIBRARY", None):
            fallback = audio_rms.pcm16le_dbfs(samples)
        self.assertAlmostEqual(fallback, expected, places=10)

    def test_compiled_accelerator_loads_when_build_artifact_exists(self) -> None:
        if audio_rms._LIBRARY_PATH.exists():
            self.assertIsNotNone(audio_rms._NATIVE_LIBRARY)


if __name__ == "__main__":
    unittest.main()
