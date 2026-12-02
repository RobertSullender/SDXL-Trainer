"""Release closed native test windows after Qt spies have been restored.

Some workflow tests create a second application window to check a restart.
Closing that window leaves its C++ owner and single-shot timers alive until
deferred deletion is delivered. Keep the session QApplication, but do not let
those closed windows leak into a later test's settings or event processing.
"""
import os
import sys

import pytest


def pytest_configure():
    # A fresh training worker selects this binary in preflight. Pytest shares
    # one process, and Diffusers fixtures can import bitsandbytes at collection.
    from sdxl_trainer.training.config import TrainingConfig

    os.environ["BNB_CUDA_VERSION"] = os.environ.get(
        "SDXL_TEST_BNB_CUDA_OVERRIDE", TrainingConfig().paged_cuda_override
    )


@pytest.fixture(autouse=True)
def release_closed_qt_windows(monkeypatch):
    yield
    # Non-GUI tests must not acquire Qt as a dependency merely for cleanup.
    widgets = sys.modules.get("PySide6.QtWidgets")
    if widgets is None:
        return
    application = widgets.QApplication.instance()
    if application is None:
        return

    from PySide6.QtCore import QCoreApplication, QEvent, QThread, QTimer
    from shiboken6 import isValid

    # Tests may patch native methods on child widgets. Undo those patches
    # while the C++ objects still exist; restoring them after delete can crash.
    monkeypatch.undo()
    for window in tuple(application.topLevelWidgets()):
        if not isValid(window) or not isinstance(window, widgets.QMainWindow) or window.isVisible():
            continue
        # Running workers belong to their explicit workflow fixture teardown.
        # Never destroy a QThread's owner while that thread is still running.
        if any(thread.isRunning() for thread in window.findChildren(QThread)):
            continue
        for timer in window.findChildren(QTimer):
            timer.stop()
        window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    application.processEvents()
