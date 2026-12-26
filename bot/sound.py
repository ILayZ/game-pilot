"""Звук, который компьютер сейчас выводит (WASAPI loopback, только ctypes). Микрофон не трогает."""
import ctypes as C
import time
import uuid

import numpy as np

ole = C.WinDLL("ole32")
LOOPBACK, SHARED, ALL = 0x00020000, 0, 23


def guid(text):
    return (C.c_ubyte * 16).from_buffer_copy(uuid.UUID(text).bytes_le)


def call(obj, index, *args):
    """Метод COM номер index; у указателей и чисел ширина задаётся типами ctypes в args."""
    table = C.cast(C.cast(obj, C.POINTER(C.c_void_p))[0], C.POINTER(C.c_void_p))
    result = C.WINFUNCTYPE(C.c_long, C.c_void_p, *[type(a) for a in args])(table[index])(obj, *args)
    if result < 0:
        raise OSError(f"звук: метод {index}, код {result & 0xFFFFFFFF:#x}")
    return result


class Loopback:
    """read() -> моно float32 с прошлого вызова. rate: отсчётов в секунду."""
    def __init__(self):
        ole.CoInitializeEx(None, 0)
        enum, device, client, capture, fmt = (C.c_void_p() for _ in range(5))
        ref = lambda x: C.c_void_p(C.addressof(x))
        self.keep = ids = [guid(x) for x in ("BCDE0395-E52F-467C-8E3D-C4579291692E", "A95664D2-9614-4F35-A746-DE8DB63617E6",
                                             "1CB9AD4C-DBFA-4c32-B178-C2F568A703B2", "C8ADBD64-E71E-48a0-A4DE-185C395CD317")]
        if ole.CoCreateInstance(ref(ids[0]), None, ALL, ref(ids[1]), C.byref(enum)) < 0:
            raise OSError("звук: нет доступа к устройствам")
        call(enum, 4, C.c_int(0), C.c_int(0), ref(device))
        call(device, 3, ref(ids[2]), C.c_int(ALL), C.c_void_p(), ref(client))
        call(client, 8, ref(fmt))
        head = C.string_at(fmt, 18)
        self.channels, self.rate, bits = int.from_bytes(head[2:4], "little"), int.from_bytes(head[4:8], "little"), int.from_bytes(head[14:16], "little")
        if bits != 32:
            raise OSError(f"звук: непривычный формат, {bits} бит")
        call(client, 3, C.c_int(SHARED), C.c_uint(LOOPBACK), C.c_longlong(20_000_000), C.c_longlong(0), fmt, C.c_void_p())
        call(client, 14, ref(ids[3]), ref(capture))
        call(client, 10)
        self.client, self.capture = client, capture

    def read(self):
        parts, size = [], C.c_uint()
        ref = lambda x: C.c_void_p(C.addressof(x))
        while True:
            call(self.capture, 5, ref(size))
            if not size.value:
                return np.concatenate(parts) if parts else np.zeros(0, np.float32)
            data, frames, flags = C.c_void_p(), C.c_uint(), C.c_uint()
            call(self.capture, 3, ref(data), ref(frames), ref(flags), C.c_void_p(), C.c_void_p())
            n = frames.value
            if flags.value & 2:                       # тишина
                parts.append(np.zeros(n, np.float32))
            else:
                x = np.frombuffer(C.string_at(data, n * self.channels * 4), np.float32)
                parts.append(x.reshape(n, self.channels).mean(1))
            call(self.capture, 4, C.c_uint(n))
