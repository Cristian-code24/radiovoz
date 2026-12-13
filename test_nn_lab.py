from __future__ import annotations

import json
import logging
import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import numpy as np
    import torch

    from nn_bandit import (
        ACTIONS,
        EventLogger,
        RewardMLP,
        SafetyRules,
        encode_event,
        load_model,
        read_events,
        recommend_action,
        save_model,
        get_live_snapshot,
    )
    from demo_lab import LabDemo
    from train_nn import train
except ModuleNotFoundError as error:
    if error.name in ("numpy", "torch", "matplotlib"):
        raise unittest.SkipTest("Instala requirements-nn-lab.txt para ejecutar estas pruebas")
    raise


def event(action: str = "time", event_type: str = "manual_play") -> dict:
    return {
        "timestamp_utc": "2026-12-13T12:30:00Z",
        "hour": 12,
        "minute": 30,
        "is_weekend": True,
        "songs_since_announcement": 3,
        "rms_dbfs": -42.5,
        "seconds_since_silence": 5.0,
        "trigger_mode": "track_end",
        "action": action,
        "event_type": event_type,
        "reward": 1.0,
    }


class NNLabTests(unittest.TestCase):
    def test_jsonl_round_trip_skips_corrupt_lines_and_clamps_song_count(self) -> None:
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "events.jsonl"
            logger = EventLogger(path)
            saved = logger.log(
                "manual_play",
                "time",
                trigger_mode="manual",
                songs_since_announcement=9,
                rms_dbfs=-44.0,
            )
            with path.open("a", encoding="utf-8") as stream:
                stream.write("{this is invalid}\n")
            with path.open("ab") as stream:
                stream.write(b"\xff\n")

            with self.assertLogs("nn_bandit", level=logging.WARNING):
                events = read_events(path)
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0], saved)
            self.assertEqual(events[0]["songs_since_announcement"], 5)
            self.assertTrue(events[0]["timestamp_utc"].endswith("Z"))

    def test_mlp_forward_pass_and_weight_round_trip(self) -> None:
        features = torch.from_numpy(encode_event(event()))[None, :]
        model = RewardMLP()
        prediction = model(features)
        self.assertEqual(tuple(prediction.shape), (1, 1))

        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.pt"
            save_model(model, path)
            restored = load_model(path)
            with torch.no_grad():
                torch.testing.assert_close(prediction, restored(features))

    def test_small_dataset_trains_without_non_finite_loss(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            logger = EventLogger(root / "events.jsonl")
            for index in range(5):
                logger.log(
                    "like" if index % 2 else "auto_play",
                    ACTIONS[index % len(ACTIONS)],
                    trigger_mode="track_end",
                    reward=1.0 if index % 2 else 0.5,
                )

            snapshots = []
            metrics = train(
                root / "events.jsonl",
                root / "nn_bandit.pt",
                epochs=4,
                snapshot_callback=snapshots.append,
                snapshot_safe_actions=("time", "humidity"),
            )
            self.assertEqual(metrics["samples"], 5)
            self.assertTrue(torch.isfinite(torch.tensor(metrics["loss_initial"])))
            self.assertTrue(torch.isfinite(torch.tensor(metrics["loss_final"])))
            self.assertTrue((root / "nn_bandit.pt").is_file())
            self.assertEqual(len(metrics["loss_history"]), 4)
            self.assertTrue((root / "nn_dashboard" / "loss_curve.png").is_file())
            self.assertTrue((root / "nn_dashboard" / "reward_by_action.png").is_file())
            self.assertTrue((root / "nn_dashboard" / "heatmap_hour_action.png").is_file())
            self.assertTrue((root / "nn_dashboard" / "rms_series.png").is_file())
            self.assertEqual(len(snapshots), 4)
            self.assertTrue(all(snapshot["valid"] for snapshot in snapshots))
            self.assertEqual(snapshots[-1]["filtered_scores"]["temperature"], None)
            self.assertFalse(
                np.array_equal(snapshots[0]["weights"][0], snapshots[-1]["weights"][0])
            )
            for snapshot in snapshots:
                for values in snapshot["activations"] + snapshot["weights"]:
                    self.assertTrue(np.isfinite(values).all())
                    self.assertIsInstance(values, np.ndarray)
            self.assertEqual(
                json.loads((root / "train_metrics.json").read_text(encoding="utf-8"))["samples"],
                5,
            )

    def test_hard_safety_rules_block_mid_track_hourly_limit_and_cooldown(self) -> None:
        rules = SafetyRules(max_per_hour=2, cooldown_seconds=60)
        self.assertFalse(
            rules.allowed(
                trigger_mode="track_end",
                is_playing=True,
                launches_this_hour=0,
                seconds_since_last_launch=120,
            )
        )
        self.assertFalse(
            rules.allowed(
                trigger_mode="manual",
                is_playing=False,
                launches_this_hour=2,
                seconds_since_last_launch=120,
            )
        )
        self.assertFalse(
            rules.allowed(
                trigger_mode="manual",
                is_playing=False,
                launches_this_hour=1,
                seconds_since_last_launch=59,
            )
        )
        self.assertTrue(
            rules.allowed(
                trigger_mode="track_end",
                is_playing=False,
                launches_this_hour=1,
                seconds_since_last_launch=60,
            )
        )
        self.assertEqual(
            rules.mask_actions(
                ACTIONS,
                trigger_mode="track_end",
                is_playing=True,
                launches_this_hour=0,
                seconds_since_last_launch=60,
            ),
            [],
        )

    def test_low_sample_fallback_uses_only_actions_remaining_after_mask(self) -> None:
        class ModelMustNotRun(RewardMLP):
            def forward(self, _features):
                raise AssertionError("El modelo no debe evaluarse con pocas muestras")

        selected = recommend_action(
            ModelMustNotRun(),
            4,
            event(),
            safe_actions=("humidity", "bulletin"),
            fallback_action="time",
        )
        self.assertEqual(selected, "humidity")
        self.assertIsNone(
            recommend_action(None, 0, event(), safe_actions=(), fallback_action="time")
        )

    def test_invalid_non_finite_event_is_rejected(self) -> None:
        with TemporaryDirectory() as temporary:
            with self.assertRaises(ValueError):
                EventLogger(Path(temporary) / "events.jsonl").log(
                    "manual_play",
                    "time",
                    trigger_mode="manual",
                    rms_dbfs=float("nan"),
                )

    def test_empty_checkpoint_is_reported_as_invalid(self) -> None:
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "empty.pt"
            path.write_bytes(b"")
            with self.assertRaises(ValueError):
                load_model(path)

    def test_safe_live_snapshot_is_empty_for_untrained_and_corrupt_models(self) -> None:
        untrained = RewardMLP()
        self.assertFalse(untrained.get_live_snapshot().get("valid"))
        with TemporaryDirectory() as temporary:
            broken = Path(temporary) / "broken.pt"
            broken.write_bytes(b"not a checkpoint")
            self.assertFalse(get_live_snapshot(broken)["valid"])

            model = RewardMLP()
            model.training_steps = 1
            snapshot = model.get_live_snapshot(
                encode_event(event()),
                loss_history=(),
                event=event(),
                safe_actions=("time",),
            )
            self.assertTrue(snapshot["valid"])
            self.assertEqual(snapshot["loss_history"], [])
            self.assertIsNone(snapshot["filtered_scores"]["humidity"])
            self.assertEqual(len(snapshot["activations"]), 4)
            self.assertEqual(len(snapshot["weights"]), 3)

    def test_like_feedback_is_logged_once_and_requires_a_recent_locution(self) -> None:
        with TemporaryDirectory() as temporary:
            demo = LabDemo(Path(temporary), max_per_hour=2, cooldown=0)
            self.assertFalse(demo.feedback("like"))
            self.assertTrue(demo.launch("time", "manual"))
            self.assertTrue(demo.feedback("like"))
            self.assertFalse(demo.feedback("like"))
            self.assertFalse(demo.feedback("dislike"))

            events = read_events(Path(temporary) / "events.jsonl")
            likes = [row for row in events if row["event_type"] == "like"]
            self.assertEqual(len(likes), 1)
            self.assertEqual(likes[0]["reward"], 1.0)

    def test_lab_reopen_restores_safety_limits_and_feedback_context(self) -> None:
        with TemporaryDirectory() as temporary:
            data_dir = Path(temporary)
            logger = EventLogger(data_dir / "events.jsonl")
            now = datetime.now(timezone.utc)
            logger.log(
                "manual_play",
                "time",
                trigger_mode="manual",
                timestamp_utc=now.isoformat(),
            )
            logger.log(
                "auto_play",
                "humidity",
                trigger_mode="track_end",
                timestamp_utc=now.isoformat(),
            )
            logger.log(
                "like",
                "humidity",
                trigger_mode="track_end",
                timestamp_utc=now.isoformat(),
            )

            restored = LabDemo(data_dir, max_per_hour=2, cooldown=60)

            self.assertEqual(restored.samples, 3)
            self.assertEqual(restored.hourly_launches, 2)
            self.assertIsNotNone(restored.last_launch_monotonic)
            self.assertEqual(restored.last_context["event_type"], "like")
            self.assertTrue(restored.feedback_marked)
            self.assertFalse(restored.feedback("like"))
            self.assertFalse(restored.launch("time", "manual"))
            self.assertEqual(len(read_events(data_dir / "events.jsonl")), 3)

        with TemporaryDirectory() as temporary:
            data_dir = Path(temporary)
            EventLogger(data_dir / "events.jsonl").log(
                "manual_play",
                "time",
                trigger_mode="manual",
                timestamp_utc=now.isoformat(),
            )
            restored = LabDemo(data_dir, max_per_hour=2, cooldown=60)
            self.assertFalse(restored.launch("humidity", "manual"))


if __name__ == "__main__":
    unittest.main()
