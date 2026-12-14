import unittest
from unittest.mock import Mock, patch

from live_subtitles.capture import LoopbackCapture, list_output_devices


class CaptureTest(unittest.TestCase):
    def setUp(self):
        self.pa = self.enterContext(patch("live_subtitles.capture.pyaudio.PyAudio")).return_value
        self.pa.__enter__.return_value = self.pa
        self.host = dict(index=2, defaultOutputDevice=10)
        self.pa.get_host_api_info_by_type.return_value = self.host
        output = dict(index=10, hostApi=2, name="TV", isLoopbackDevice=False,
                      maxOutputChannels=2, maxInputChannels=0, defaultSampleRate=48000)
        self.loop = dict(output, index=11, name="TV [Loopback]", isLoopbackDevice=True,
                         maxOutputChannels=0, maxInputChannels=2)
        self.mic = dict(self.loop, index=12, name="Microphone", isLoopbackDevice=False)
        self.other = dict(self.loop, index=13, name="TV 2 [Loopback]")
        self.devices = [output, self.mic, self.loop]
        self.pa.get_device_info_generator.return_value = self.devices
        self.capture = LoopbackCapture()
        self.addCleanup(self.capture.stop)

    def test_exact_default_after_saved_device_disappears(self):
        self.devices.insert(0, self.other)
        self.capture.device_name = "Disconnected"
        with self.assertLogs("live_subtitles.capture", "WARNING"):
            self.capture.start()
        self.assertEqual(self.pa.open.call_args.kwargs["input_device_index"], 11)

    def test_settings_and_capture_guard_native_initialization(self):
        from live_subtitles.capture import _pa_lock

        def initialize():
            self.assertTrue(_pa_lock.locked())
            return self.pa

        with patch("live_subtitles.capture.pyaudio.PyAudio", side_effect=initialize) as factory:
            list_output_devices()
            self.capture.start()
            self.assertEqual(factory.call_count, 2)

    def test_device_lost_while_running(self):
        self.capture.start()
        stream = self.pa.open.return_value
        stream.is_active.return_value = True
        self.assertFalse(self.capture.disconnected())
        stream.is_active.side_effect = OSError("disconnected")
        self.assertTrue(self.capture.disconnected())
        self.capture.stop()
        self.assertFalse(self.capture.disconnected())

    def test_invalid_default_only_usable_loopback(self):
        self.host["defaultOutputDevice"] = self.mic["index"]
        self.devices.extend([dict(self.other, maxInputChannels=0),
                             dict(self.other, defaultSampleRate=0), dict(self.other, hostApi=1)])
        self.assertEqual(list_output_devices(), [self.loop["name"]])
        self.capture.device_name = self.mic["name"]
        with self.assertLogs("live_subtitles.capture", "WARNING"):
            self.capture.start()
        self.assertEqual(self.pa.open.call_args.kwargs["input_device_index"], 11)

    def test_ambiguous_default_requires_selection(self):
        self.host["defaultOutputDevice"] = -1
        self.devices.append(self.other)
        with self.assertRaisesRegex(RuntimeError, "select a playback device"):
            self.capture.start()
        self.pa.open.assert_not_called()
        self.pa.terminate.assert_called_once()
        self.capture.device_name = self.other["name"]
        self.capture.start()
        self.assertEqual(self.pa.open.call_args.kwargs["input_device_index"], 13)

    def test_no_loopback_releases_portaudio_once(self):
        self.devices[:] = [self.mic]
        with self.assertRaises(RuntimeError):
            self.capture.start()
        self.capture.stop()
        self.pa.open.assert_not_called()
        self.pa.terminate.assert_called_once()

    def test_open_failure(self):
        self.pa.open.side_effect = OSError("unplugged")
        with self.assertRaisesRegex(OSError, "unplugged"):
            self.capture.start()
        self.assertIsNone(self.capture._resampler)
        self.capture.stop()
        self.pa.terminate.assert_called_once()

    def test_failed_stream_start_has_an_owner(self):
        stream = self.pa.open.return_value
        stream.start_stream.side_effect = OSError("disabled")
        with self.assertRaisesRegex(OSError, "disabled"):
            self.capture.start()
        self.assertFalse(self.pa.open.call_args.kwargs["start"])
        self.capture.stop()
        stream.close.assert_called_once()
        self.pa.terminate.assert_called_once()

    def test_failed_controller_start_disposes_unloaded_engine(self):
        from live_subtitles.app import LiveController
        from live_subtitles.settings import Settings

        self.devices.clear()
        controller = LiveController(Settings())
        engine = Mock()
        with patch.dict("os.environ", LIVE_SUBTITLES_VULKAN="1"), patch(
            "live_subtitles.parakeet_engine.ParakeetVulkanEngine", return_value=engine
        ), self.assertLogs("live_subtitles.app", "ERROR"):
            controller.running = True
            controller._start(controller._gen)
        self.assertFalse(controller.running)
        self.assertIsNone(controller.recognizer)
        self.assertIsNone(controller.capture)
        controller.stop()
        engine.load.assert_not_called()
        engine.close.assert_called_once()
        self.pa.terminate.assert_called_once()
