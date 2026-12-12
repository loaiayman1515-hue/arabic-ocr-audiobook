"""Example plugin provider loaded through OCR_PROVIDER='tests.unit.plugin_example:PluginOCR'.
Shows how a new engine (e.g. a fine-tuned model, or 3arab-TTS on the TTS side) is added without
changing services: subclass the base interface and accept the Settings object."""

from arabic_ocr.providers.ocr.implementations.fake import FakeOCR


class PluginOCR(FakeOCR):
    name = "plugin_example"

    def __init__(self, settings):
        super().__init__(default_text="plugin")
