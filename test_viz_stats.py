from __future__ import annotations

import builtins
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtWidgets import QApplication
    from live_nn_view import LiveNNView
    from stats_panel import StatisticsDialog
    from viz_stats import NeuralLabTab
except ModuleNotFoundError as error:
    if error.name in ("PySide6", "numpy", "torch", "matplotlib"):
        raise unittest.SkipTest("Instala requirements-nn-lab.txt para probar la pestaña Lab NN")
    raise

from session_stats import SessionStats


class NeuralStatisticsTabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.application = QApplication.instance() or QApplication([])

    def test_statistics_window_hosts_active_paused_lab_tab_with_empty_data(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            session = SessionStats(root / "session_stats.jsonl")
            dialog = StatisticsDialog(
                session.path,
                store=session,
                lab_data_dir=root / "nn_lab",
            )
            dialog.show()
            self.application.processEvents()

            self.assertEqual(dialog.tabs.count(), 2)
            self.assertEqual(dialog.tabs.tabText(1), "Red neuronal / Lab NN")
            self.assertIsInstance(dialog.lab_tab, NeuralLabTab)
            lab_tab = dialog.lab_tab
            self.assertIsInstance(lab_tab.live_view, LiveNNView)
            self.assertIsNotNone(lab_tab.canvas)
            self.assertEqual(lab_tab.like_button.text(), "Me gusta")
            self.assertEqual(lab_tab.dislike_button.text(), "No me gusta")
            self.assertEqual(lab_tab._live_timer.interval(), 280)
            self.assertFalse(lab_tab._live_timer.isActive())
            self.assertIn("Sin eventos", lab_tab.status_label.text())

            dialog.tabs.setCurrentIndex(1)
            self.application.processEvents()
            self.assertTrue(lab_tab._live_timer.isActive())
            dialog.tabs.setCurrentIndex(0)
            self.application.processEvents()
            self.assertFalse(lab_tab._live_timer.isActive())
            dialog.close()

    def test_corrupt_checkpoint_keeps_empty_snapshot_and_refresh_works(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_dir = root / "nn_lab"
            data_dir.mkdir()
            (data_dir / "nn_bandit.pt").write_bytes(b"bad checkpoint")
            tab = NeuralLabTab(data_dir)
            tab.refresh_charts()

            self.assertFalse(tab.demo.live_snapshot()["valid"])
            self.assertIn("Sin eventos", tab.status_label.text())

    def test_missing_lab_dependency_notice_includes_launch_commands(self) -> None:
        original_import = builtins.__import__

        def import_without_lab(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "viz_stats":
                raise ModuleNotFoundError("No module named 'torch'", name="torch")
            return original_import(name, globals, locals, fromlist, level)

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            session = SessionStats(root / "session_stats.jsonl")
            with patch("builtins.__import__", new=import_without_lab):
                dialog = StatisticsDialog(
                    session.path,
                    store=session,
                    lab_data_dir=root / "nn_lab",
                )

            notice = dialog.lab_tab.layout().itemAt(0).widget().text()
            self.assertEqual(dialog.tabs.tabText(0), "Sesión")
            self.assertEqual(dialog.tabs.tabText(1), "Red neuronal / Lab NN")
            self.assertIn("falta torch", notice)
            self.assertIn(".venv-nn/bin/python main.py", notice)
            self.assertIn(".venv-nn/bin/python stats_panel.py", notice)
            dialog.close()

    def test_new_session_button_clears_view_but_keeps_lab_files_and_history(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            session = SessionStats(root / "session_stats.jsonl")
            session.record("action_started", category="manual", action="time")
            session.record("action_started", category="automatic", action="humidity")
            session.record("action_stopped", category="cut", action="time")
            session.record("level", dbfs=-32.5)

            lab_dir = root / "nn_lab"
            lab_dir.mkdir()
            events_path = lab_dir / "events.jsonl"
            model_path = lab_dir / "nn_bandit.pt"
            events_path.write_bytes(b"keep lab events\n")
            model_path.write_bytes(b"keep model checkpoint\n")

            dialog = StatisticsDialog(
                session.path,
                session_id=session.session_id,
                store=session,
                lab_data_dir=lab_dir,
            )
            previous_session_id = session.session_id
            self.assertEqual(dialog.metric_labels["manual"].text(), "1")
            self.assertEqual(dialog.metric_labels["automatic"].text(), "1")
            self.assertEqual(dialog.metric_labels["cut"].text(), "1")

            dialog.new_session_button.click()

            self.assertNotEqual(dialog.session_id, previous_session_id)
            self.assertEqual(dialog.metric_labels["manual"].text(), "0")
            self.assertEqual(dialog.metric_labels["automatic"].text(), "0")
            self.assertEqual(dialog.metric_labels["cut"].text(), "0")
            self.assertEqual(events_path.read_bytes(), b"keep lab events\n")
            self.assertEqual(model_path.read_bytes(), b"keep model checkpoint\n")
            self.assertEqual(len(session.records()), 5)
            dialog.close()

    def test_statistics_counters_restore_after_reopening_the_app(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "session_stats.jsonl"
            original = SessionStats(path)
            original.record("action_started", category="manual", action="time")
            original.record("action_started", category="automatic", action="humidity")
            original.record("action_stopped", category="cut", action="time")
            original.record("level", dbfs=-32.5)

            restored = SessionStats(path)
            dialog = StatisticsDialog(
                path,
                session_id=restored.session_id,
                store=restored,
                lab_data_dir=root / "nn_lab",
            )

            self.assertEqual(dialog.metric_labels["manual"].text(), "1")
            self.assertEqual(dialog.metric_labels["automatic"].text(), "1")
            self.assertEqual(dialog.metric_labels["cut"].text(), "1")
            levels = [
                record
                for record in dialog.rms_chart._records
                if record.get("event") == "level"
            ]
            self.assertEqual(len(levels), 1)
            self.assertEqual(levels[0]["dbfs"], -32.5)
            dialog.close()


if __name__ == "__main__":
    unittest.main()
