from __future__ import annotations

import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QWidget


def enable_wayland_transparency(widget: QWidget) -> bool:
    supported = (
        os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland"
        or "wayland" in QApplication.platformName().lower()
    )
    if supported:
        widget.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
    return supported
