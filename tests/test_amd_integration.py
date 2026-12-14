import os
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from live_subtitles.enhancement import Enhancer


class IntegrationTest(unittest.TestCase):
    def test_old_generation_cannot_repopulate_overlay(self):
        from live_subtitles.app import App
        ui = Mock()
        ui.live._gen = 2
        ui.live.running = True
        App._on_words(ui, 1, ["old"], [])
        ui.builder.add.assert_not_called()
        App._on_words(ui, 2, ["new"], [])
        ui.builder.add.assert_called_once()

    def test_resampler_release_after_device_failure(self):
        from live_subtitles.capture import LoopbackCapture
        import soxr
        capture = LoopbackCapture()
        capture._resampler = soxr.ResampleStream(48000, 16000, 1)
        capture._callback(np.zeros((2400, 2), np.float32).tobytes(), 2400, None, 0)
        stream = capture._stream = Mock()
        stream.stop_stream.side_effect = OSError("disconnected")
        with self.assertLogs("live_subtitles.capture", level="ERROR"):
            capture.stop()
        stream.close.assert_called_once()
        self.assertIsNone(capture._resampler)

    def test_failure_drains_dry_audio(self):
        enhancer = Enhancer.__new__(Enhancer)
        enhancer.filter = Mock(side_effect=RuntimeError())
        enhancer.buffer = np.ones(640, np.float32)
        with self.assertLogs("live_subtitles.enhancement", level="ERROR"):
            dry, wet = enhancer.push(np.zeros(160, np.float32))
        self.assertEqual(len(dry), 800)
        np.testing.assert_array_equal(wet, dry)
        self.assertIsNone(enhancer.filter)

    @patch.dict(os.environ, QT_QPA_PLATFORM="offscreen", LIVE_SUBTITLES_VULKAN="1")
    def test_offscreen_settings_and_render(self):
        from PySide6.QtWidgets import QApplication
        from PySide6.QtCore import QRectF
        from PySide6.QtGui import QImage, QPainter
        from live_subtitles.settings import Settings
        from live_subtitles.settings_window import SettingsWindow
        from live_subtitles.diarization_live import ColoredLine
        from live_subtitles.renderer import paint_captions

        app = QApplication.instance() or QApplication([])
        settings = Settings.from_dict({"layout": {"max_lines": 2}})
        window = SettingsWindow(settings, lambda: [])
        self.assertFalse(window.widgets["language"].isEnabled())
        self.assertFalse(settings.layout.speaker_rows)
        window.widgets["speaker_rows"].click()
        window.widgets["speaker_names"].textEdited.emit("Ada, Max")
        window.refresh()
        self.assertTrue(settings.layout.speaker_rows)
        self.assertEqual(window.widgets["speaker_names"].text(), "Ada, Max")
        image = QImage(1100, 300, QImage.Format.Format_ARGB32)
        image.fill(0)
        painter = QPainter(image)
        try:
            paint_captions(painter, QRectF(image.rect()), [
                ColoredLine([("Ada: Warte!", 0)]), ColoredLine([("Max: Nein!", 1)])], settings.appearance)
        finally:
            painter.end()
        self.assertTrue(any(image.constBits()))
        window.deleteLater()
        app.processEvents()

    def test_filter_alignment(self):
        lab = Path(__file__).resolve().parents[2] / "parakeet-vulkan-lab"
        model = lab / "models/dpdfnet2.onnx"
        if not model.is_file():
            self.skipTest("local DPDFNet2 unavailable")
        from lab.advanced_asr_lab import read_wav
        sample = Path(__file__).resolve().parents[1] / "benchmark-results/corpus/de_male_normal.wav"
        if not sample.is_file():
            self.skipTest("local German fixture unavailable")
        x = read_wav(sample)
        enhancer = Enhancer(model)
        padded = np.pad(x, (0, 960))
        blocks = [enhancer.push(padded[i:i+801]) for i in range(0, len(padded), 801)]
        self.assertIsNotNone(enhancer.filter)
        dry, wet = [np.concatenate(row)[:len(x)] for row in zip(*blocks)]
        np.testing.assert_array_equal(dry, x)
        self.assertEqual(wet.shape, x.shape)
        self.assertFalse(np.array_equal(wet, x))
        lag = np.argmax(np.correlate(wet, x[800:-800], mode="valid")) - 800
        self.assertEqual(lag, 0)
