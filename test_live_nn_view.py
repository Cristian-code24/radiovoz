from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    import numpy as np
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtWidgets import QApplication
    from live_nn_view import LiveNNView
    from nn_bandit import empty_live_snapshot
except ModuleNotFoundError as error:
    if error.name in ("numpy", "PySide6", "torch"):
        raise unittest.SkipTest("Instala requirements-nn-lab.txt para probar el visor")
    raise


class LiveNNViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.application = QApplication.instance() or QApplication([])

    def render(self, view: LiveNNView) -> None:
        image = QImage(view.size(), QImage.Format.Format_ARGB32)
        painter = QPainter(image)
        try:
            view.render(painter, QPoint())
        finally:
            painter.end()

    def test_empty_snapshot_and_snapshot_without_loss_history_render(self) -> None:
        view = LiveNNView()
        view.resize(800, 600)
        view.set_snapshot(empty_live_snapshot())
        self.render(view)
        rest_activations, rest_weights = view._display_layers()
        self.assertEqual([layer.size for layer in rest_activations], [14, 16, 16, 4])
        self.assertEqual([weight.shape for weight in rest_weights], [(16, 14), (16, 16), (4, 16)])
        self.assertTrue(all(not np.any(layer) for layer in rest_activations))

        snapshot = {
            "valid": True,
            "training_steps": 1,
            "activations": [
                np.zeros(14, dtype=np.float32),
                np.zeros(32, dtype=np.float32),
                np.zeros(32, dtype=np.float32),
                np.zeros(1, dtype=np.float32),
            ],
            "weights": [
                np.pad(
                    np.asarray([[0.6]], dtype=np.float32),
                    ((0, 31), (0, 13)),
                ),
                np.pad(
                    np.asarray([[-0.5]], dtype=np.float32),
                    ((0, 31), (0, 31)),
                ),
                np.pad(np.asarray([[0.7]], dtype=np.float32), ((0, 0), (0, 31))),
            ],
            "loss_history": [],
            "raw_scores": {
                "time": 0.1,
                "temperature": 0.2,
                "humidity": -0.1,
                "bulletin": 0.3,
            },
            "filtered_scores": {
                "time": 0.1,
                "temperature": None,
                "humidity": -0.1,
                "bulletin": 0.3,
            },
            "safe_actions": ["time", "humidity", "bulletin"],
            "event": {
                "hour": 13,
                "minute": 4,
                "rms_dbfs": -40.0,
                "songs_since_announcement": 2,
                "action": "time",
                "event_type": "like",
                "reward": 1.0,
            },
        }
        view.set_snapshot(snapshot)
        self.render(view)
        self.assertEqual(view.snapshot["loss_history"], [])
        activations, weights = view._display_layers()
        self.assertEqual([layer.size for layer in activations], [14, 16, 16, 4])
        self.assertEqual([weight.shape for weight in weights], [(16, 14), (16, 16), (4, 16)])
        np.testing.assert_allclose(activations[-1], [0.1, 0.2, -0.1, 0.3])
        self.assertGreater(weights[0][0, 0], 0)
        self.assertLess(weights[1][0, 0], 0)
        self.assertGreater(weights[2][0, 0], 0)
        self.assertEqual(view.snapshot["event"]["event_type"], "like")

    def test_view_rejects_tensors_and_non_finite_snapshots(self) -> None:
        view = LiveNNView()
        invalid = {
            "valid": True,
            "activations": [np.asarray([np.nan])],
            "weights": [],
        }
        with self.assertRaises(ValueError):
            view.set_snapshot(invalid)


if __name__ == "__main__":
    unittest.main()
