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

    def test_reload_restores_latest_session_and_ignores_corrupt_lines(self) -> None:
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "session_stats.jsonl"
            original = SessionStats(path)
            original.record("action_started", category="manual", action="time")
            original_session_id = original.session_id
            with path.open("a", encoding="utf-8") as output:
                output.write("{corrupt json\n")

            restored = SessionStats(path)

            self.assertEqual(restored.session_id, original_session_id)
            self.assertEqual(len(restored.records()), 1)
            self.assertEqual(restored.records()[0]["category"], "manual")

    def test_new_visual_session_is_persisted_without_deleting_history(self) -> None:
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "session_stats.jsonl"
            stats = SessionStats(path)
            stats.record("action_started", category="automatic", action="humidity")
            previous_session_id = stats.session_id

            new_session_id = stats.start_new_session()
            stats.record("level", dbfs=-32.5)
            restored = SessionStats(path)

            self.assertNotEqual(new_session_id, previous_session_id)
            self.assertEqual(restored.session_id, new_session_id)
            self.assertEqual(len(restored.records()), 3)
            self.assertEqual(restored.records()[0]["session_id"], previous_session_id)
            self.assertEqual(restored.records()[1]["event"], "session_view_reset")
            self.assertEqual(restored.records()[2]["dbfs"], -32.5)

    def test_empty_or_corrupt_history_starts_with_an_empty_view(self) -> None:
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "session_stats.jsonl"
            path.touch()
            stats = SessionStats(path)
            self.assertEqual(stats.records(), [])

            path.write_bytes(b"not json\n\xff\n")
            stats.reload()
            self.assertEqual(stats.records(), [])


if __name__ == "__main__":
    unittest.main()
