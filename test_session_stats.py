from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from session_stats import SessionStats


class SessionStatsTests(unittest.TestCase):
    def test_records_are_private_local_json_lines_and_reloadable(self) -> None:
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "state" / "session_stats.jsonl"
            stats = SessionStats(path)
            stats.record("silence", dbfs=-61.4, duration_seconds=3.2)

            stored = json.loads(path.read_text(encoding="utf-8").strip())
            self.assertEqual(stored["event"], "silence")
            self.assertEqual(stored["session_id"], stats.session_id)
            self.assertEqual(stats.records()[0]["duration_seconds"], 3.2)

            reloaded = SessionStats(path)
            self.assertEqual(reloaded.records()[0]["event"], "silence")

    def test_non_finite_samples_are_rejected(self) -> None:
        with TemporaryDirectory() as temporary:
            stats = SessionStats(Path(temporary) / "events.jsonl")
            with self.assertRaises(ValueError):
                stats.record("level", dbfs=float("nan"))
            self.assertEqual(stats.records(), [])


if __name__ == "__main__":
    unittest.main()
