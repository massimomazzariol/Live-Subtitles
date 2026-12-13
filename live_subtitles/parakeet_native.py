import ctypes as C
import json
import os
from pathlib import Path

import numpy as np


class Parakeet:
    def __init__(self, dll, model, device="Vulkan0"):
        dll = Path(dll).resolve()
        model = Path(model).resolve()

        os.environ["PARAKEET_DEVICE"] = device

        self.dll_dir = os.add_dll_directory(str(dll.parent))
        self.lib = C.CDLL(str(dll))

        self.ctx = None
        self.stream = None

        ptr = C.c_void_p
        char = C.c_char_p
        integer = C.c_int
        pcm = C.POINTER(C.c_float)

        def bind(name, result, *arguments):
            fn = getattr(self.lib, "parakeet_capi_" + name)
            fn.restype = result
            fn.argtypes = list(arguments)
            setattr(self, "_" + name, fn)

        bind("abi_version", integer)
        bind("load", ptr, char)
        bind("load_error", char)
        bind("last_error", char, ptr)
        bind("free", None, ptr)
        bind("free_string", None, ptr)

        bind("stream_kind", integer, ptr)
        bind("stream_begin_lang", ptr, ptr, char)
        bind("stream_feed_json", ptr, ptr, pcm, integer)
        bind("stream_finalize_json", ptr, ptr)
        bind("stream_info_json", ptr, ptr)
        bind("stream_free", None, ptr)

        abi = self._abi_version()
        print("Parakeet ABI:", abi, flush=True)

        if abi != 11:
            raise RuntimeError(f"Unexpected ABI: {abi}")

        self.ctx = self._load(str(model).encode("utf-8"))

        if not self.ctx:
            error = self._load_error()
            raise RuntimeError(error)

        print("Stream kind:", self._stream_kind(self.ctx))

    def _json(self, address):
        if not address:
            raise RuntimeError(self._last_error(self.ctx))

        try:
            return json.loads(
                C.string_at(address).decode("utf-8")
            )
        finally:
            self._free_string(address)

    def start(self, language="auto"):
        self.stop()

        self.stream = self._stream_begin_lang(
            self.ctx, language.encode("utf-8")
        )

        if not self.stream:
            raise RuntimeError(self._last_error(self.ctx))

        return self._json(
            self._stream_info_json(self.stream)
        )

    def feed(self, audio):
        audio = np.ascontiguousarray(
            audio, dtype=np.float32
        )

        if audio.ndim != 1:
            raise ValueError("Expected mono PCM")

        address = self._stream_feed_json(
            self.stream,
            audio.ctypes.data_as(C.POINTER(C.c_float)),
            audio.size
        )

        return self._json(address)

    def finalize(self):
        return self._json(
            self._stream_finalize_json(self.stream)
        )

    def stop(self):
        if self.stream:
            self._stream_free(self.stream)
            self.stream = None

    def close(self):
        self.stop()

        if self.ctx:
            self._free(self.ctx)
            self.ctx = None
        self.dll_dir.close()
