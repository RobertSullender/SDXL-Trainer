"""Read PNG color-key alpha before Pillow reduces source samples to eight bits."""
import ctypes
from functools import cache
import os

from PIL import Image


class _PngImage(ctypes.Structure):
    # Public png_image structure, simplified read API version 1, from png.h.
    _fields_ = [
        ("opaque", ctypes.c_void_p),
        ("version", ctypes.c_uint32),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("format", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("colormap_entries", ctypes.c_uint32),
        ("warning_or_error", ctypes.c_uint32),
        ("message", ctypes.c_char * 64),
    ]


@cache
def _libpng():
    try:
        lib = ctypes.CDLL("libpng16.so.16")
    except OSError as exc:
        raise OSError("Reading PNG color-key transparency requires the Ubuntu libpng16-16t64 package.") from exc
    pointer = ctypes.POINTER(_PngImage)
    lib.png_image_begin_read_from_file.argtypes = (pointer, ctypes.c_char_p)
    lib.png_image_begin_read_from_file.restype = ctypes.c_int
    lib.png_image_finish_read.argtypes = (pointer, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p)
    lib.png_image_finish_read.restype = ctypes.c_int
    lib.png_image_free.argtypes = (pointer,)
    lib.png_image_free.restype = None
    return lib


def color_key_alpha(source_fd: int, size: tuple[int, int]) -> Image.Image:
    """Match the tRNS key at its original bit depth, including interlaced PNGs."""
    lib = _libpng()
    header = _PngImage(version=1)
    # Linux procfs lets libpng read the already-open inode on an independent
    # cursor, even if the source pathname is concurrently moved or replaced.
    path = os.fsencode(f"/proc/self/fd/{source_fd}")
    try:
        if not lib.png_image_begin_read_from_file(ctypes.byref(header), path):
            raise OSError(header.message.decode(errors="replace"))
        if (header.width, header.height) != size:
            raise ValueError("PNG dimensions changed while reading its transparency.")
        header.format = 1  # PNG_FORMAT_GA, one grayscale byte followed by one alpha byte
        pixels = bytearray(2 * header.width * header.height)
        buffer = (ctypes.c_ubyte * len(pixels)).from_buffer(pixels)
        if not lib.png_image_finish_read(ctypes.byref(header), None, buffer, 0, None):
            raise OSError(header.message.decode(errors="replace"))
        return Image.frombuffer("L", size, pixels[1::2], "raw", "L", 0, 1)
    finally:
        lib.png_image_free(ctypes.byref(header))
