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
            self.assertEqual(reloaded.recommend_action(14, 20, 2), "bulletin")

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


if __name__ == "__main__":
    unittest.main()
