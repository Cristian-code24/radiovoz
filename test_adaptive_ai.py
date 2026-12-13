from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from adaptive_ai import AdaptiveAI, AdaptivePolicy


class AdaptiveAITests(unittest.TestCase):
    def test_disabled_ai_returns_manual_values_without_learning(self) -> None:
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "ai_memory.json"
            ai = AdaptiveAI(path, enabled=False)
            manual = AdaptivePolicy(-47.0, 0.8, 24.0)

            self.assertEqual(ai.policy(-47.0, 0.8, 24.0), manual)
            ai.record_action("bulletin", 14, 3)
            self.assertFalse(path.exists())

    def test_invalid_memory_is_reported_and_defaults_are_used(self) -> None:
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "ai_memory.json"
            path.write_text('{"version": 1, "noise_samples": 1e309}', encoding="utf-8")

            ai = AdaptiveAI(path, enabled=True)

            self.assertIn("No se pudo cargar ai_memory.json", ai.load_warning)
            self.assertEqual(ai._memory["noise_samples"], 0)

    def test_manual_choices_and_stop_interventions_are_persisted(self) -> None:
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "ai_memory.json"
            ai = AdaptiveAI(path, enabled=True)
            ai.record_action("bulletin", 14, 2, restarted=True)
            for _ in range(5):
                ai.record_action("bulletin", 14, 2)
            ai.record_stop("bulletin", 14, 2)

            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["contexts"]["2:2"]["bulletin"], {"wins": 6.5, "losses": 1.0})
            self.assertEqual(saved["cooldown_adjustment_seconds"], 1.0)
            reloaded = AdaptiveAI(path, enabled=True)
            reloaded._memory["last_action_at"] = 0.0
            reloaded._memory["last_action"] = ""
            reloaded._memory["hourly_counts"] = {}
            reloaded._memory["max_locutions_per_hour"] = 5
            self.assertEqual(reloaded.recommend_action(14, 20, 2), "bulletin")

    def test_like_feedback_updates_context_and_local_preferences(self) -> None:
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "ai_memory.json"
            ai = AdaptiveAI(path, enabled=True)
            ai.record_like("temperature", 14, 2)

            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(
                saved["contexts"]["2:2"]["temperature"],
                {"wins": 1.0, "losses": 0.0},
            )
            self.assertEqual(saved["liked_actions"]["temperature"], 1.0)
            self.assertEqual(
                saved["daypart_preferences"][ai._daypart(14)]["temperature"],
                1.0,
            )

    def test_manual_preferences_are_persisted_and_reloaded(self) -> None:
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "ai_memory.json"
            ai = AdaptiveAI(path, enabled=True)
            ai.record_manual_preferences(-50.0, 4.0, 2.0, 45.0)

            saved = json.loads(path.read_text(encoding="utf-8"))
            preferences = saved["manual_preferences"]
            self.assertEqual(preferences["samples"], 1)
            self.assertEqual(preferences["silence_threshold_dbfs"], -50.0)
            self.assertEqual(preferences["silence_hold_seconds"], 4.0)
            self.assertEqual(preferences["silence_wait_seconds"], 2.0)
            self.assertEqual(preferences["auto_cooldown_seconds"], 45.0)

            reloaded = AdaptiveAI(path, enabled=True)
            self.assertIn("1 preferencias manuales guardadas", reloaded.manual_preferences_reason())

    def test_policy_adapts_threshold_and_wait_but_keeps_manual_settings_when_off(self) -> None:
        with TemporaryDirectory() as temporary:
            ai = AdaptiveAI(Path(temporary) / "ai_memory.json", enabled=True)
            ai.observe_audio_level(-44.0, manual_threshold_dbfs=-48.0)
            ai.record_action("time", 10, 0, seconds_since_silence=1.0)
            adaptive = ai.policy(-48.0, 1.0, 10.0)
            self.assertGreater(adaptive.silence_threshold_dbfs, -58.0)
            self.assertEqual(ai._memory["wait_adjustment_seconds"], -0.15)
            self.assertEqual(adaptive.wait_seconds, 1.0)

            ai.set_enabled(False)
            self.assertEqual(ai.policy(-48.0, 1.0, 10.0), AdaptivePolicy(-48.0, 1.0, 10.0))

    def test_adaptive_policy_clamps_every_parameter_to_safe_bounds(self) -> None:
        with TemporaryDirectory() as temporary:
            ai = AdaptiveAI(Path(temporary) / "ai_memory.json", enabled=True)
            ai._memory.update(
                {
                    "noise_floor_dbfs": -100.0,
                    "hold_adjustment_seconds": -3.0,
                    "wait_adjustment_seconds": -5.0,
                    "cooldown_adjustment_seconds": -30.0,
                }
            )

            lower = ai.policy(-100.0, -100.0, -100.0, -100.0)
            self.assertEqual(
                lower,
                AdaptivePolicy(-65.0, 1.0, 30.0, 3.0),
            )

            ai._memory.update(
                {
                    "noise_floor_dbfs": 0.0,
                    "hold_adjustment_seconds": 5.0,
                    "wait_adjustment_seconds": 5.0,
                    "cooldown_adjustment_seconds": 30.0,
                }
            )
            upper = ai.policy(0.0, 100.0, 1000.0, 100.0)
            self.assertEqual(
                upper,
                AdaptivePolicy(-35.0, 15.0, 300.0, 20.0),
            )

    def test_noise_learning_ignores_program_material_and_digital_silence(self) -> None:
        with TemporaryDirectory() as temporary:
            ai = AdaptiveAI(Path(temporary) / "ai_memory.json", enabled=True)
            ai.observe_audio_level(-30.0, manual_threshold_dbfs=-48.0)
            ai.observe_audio_level(-90.0, manual_threshold_dbfs=-48.0)
            self.assertEqual(ai._memory["noise_samples"], 0)

            ai.observe_audio_level(-60.0, manual_threshold_dbfs=-48.0)
            self.assertEqual(ai._memory["noise_samples"], 1)

    def test_stop_intervention_raises_hold_and_cooldown_within_bounds(self) -> None:
        with TemporaryDirectory() as temporary:
            ai = AdaptiveAI(Path(temporary) / "ai_memory.json", enabled=True)
            ai.record_stop("time", 10, 0)

            policy = ai.policy(-48.0, 1.0, 30.0, 2.0)
            self.assertEqual(policy.hold_seconds, 3.5)
            self.assertEqual(policy.cooldown_seconds, 31.0)

    def test_track_end_suggestions_follow_hour_and_song_count_context(self) -> None:
        with TemporaryDirectory() as temporary:
            ai = AdaptiveAI(Path(temporary) / "ai_memory.json")
            self.assertEqual(ai.recommend_action(9, 0, 1), "time")
            self.assertEqual(ai.recommend_action(9, 15, 3), "bulletin")
            self.assertEqual(ai.recommend_action(9, 15, 1), "time")

    def test_hourly_action_waits_at_least_fifty_five_minutes(self) -> None:
        with TemporaryDirectory() as temporary:
            ai = AdaptiveAI(Path(temporary) / "ai_memory.json", enabled=True)
            ai.record_action("time", 9, 0)

            ai._memory["last_time_announcement_at"] = ai._memory["last_time_announcement_at"] - (30 * 60)
            self.assertEqual(
                ai.recommend_action(9, 30, 1),
                "temperature",
            )

            ai._memory["last_time_announcement_at"] = ai._memory["last_time_announcement_at"] - (150 * 60)
            self.assertEqual(
                ai.recommend_action(9, 30, 1),
                "time",
            )

    def test_scheduling_limit_spacing_and_dislike_are_persisted(self) -> None:
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "ai_memory.json"
            ai = AdaptiveAI(path, enabled=True)
            ai.configure_scheduling(1, 10, True)
            ai.record_action("time", 9, 0)
            ai.record_dislike("temperature", 9, 1)

            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertTrue(saved["conservative_mode"])
            self.assertEqual(saved["max_locutions_per_hour"], 1)
            self.assertEqual(saved["minimum_spacing_minutes"], 10)
            self.assertEqual(saved["disliked_actions"]["temperature"], 1.0)

    def test_maximum_per_hour_and_minimum_spacing_block_locutions(self) -> None:
        with TemporaryDirectory() as temporary:
            ai = AdaptiveAI(Path(temporary) / "ai_memory.json", enabled=True)
            ai.configure_scheduling(1, 15, False)
            ai.record_action("time", 9, 0)

            result = ai.recommend_action(9, 15, 1)
            self.assertIn(result, ("temperature", "humidity", "bulletin"))

    def test_daily_summary_and_daypart_learning_are_available(self) -> None:
        with TemporaryDirectory() as temporary:
            ai = AdaptiveAI(Path(temporary) / "ai_memory.json", enabled=True)
            ai.record_action("temperature", 9, 2)

            summary = ai.daily_summary()
            self.assertIn("temperatura 1", summary)
            self.assertTrue(ai._memory["daypart_preferences"])


if __name__ == "__main__":
    unittest.main()
