import struct
import zlib

from PIL import Image, ImageCms
import pytest

from sdxl_trainer.dataset import ApprovedCrop, DatasetProject, load_crop_preview


PAD = (35, 69, 103)


def write_png(path, depth, color_type, row, key=None):
    """Four samples per row, in PNG byte order (including depths Pillow cannot write)."""
    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

    header = struct.pack(">IIBBBBB", 4, 1, depth, color_type, 0, 0, 0)
    data = chunk(b"IHDR", header)
    if key is not None:
        data += chunk(b"tRNS", struct.pack(">" + "H" * len(key), *key))
    data += chunk(b"IDAT", zlib.compress(b"\0" + row)) + chunk(b"IEND", b"")
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + data)


@pytest.mark.parametrize("depth,color_type,row,key,expected", [
    (1, 0, b"\x50", (1,), [0, PAD, 0, PAD]),
    (2, 0, b"\x1b", (1,), [0, PAD, 170, 255]),
    (4, 0, b"\x03\x4f", (3,), [0, PAD, 68, 255]),
    (8, 0, bytes([0, 42, 43, 255]), (42,), [0, PAD, 43, 255]),
    (16, 0, struct.pack(">4H", 0, 32767, 32768, 65535), None, [0, 127, 128, 255]),
    (16, 0, struct.pack(">4H", 0, 32768, 32769, 65535), (32768,), [0, PAD, 128, 255]),
    (16, 0, struct.pack(">4H", 0, 500, 501, 65535), (500,), [0, PAD, 2, 255]),
    (8, 2, bytes([1, 2, 3, 1, 2, 4, 1, 3, 3, 2, 2, 3]),
     (1, 2, 3), [PAD, (1, 2, 4), (1, 3, 3), (2, 2, 3)]),
    (16, 2, struct.pack(">12H", 500, 256, 65535, 501, 256, 65535, 500, 257, 65535, 500, 256, 65534),
     (500, 256, 65535), [PAD, (1, 1, 255), (1, 1, 255), (1, 1, 255)]),
])
def test_png_source_samples_and_color_keys(tmp_path, depth, color_type, row, key, expected):
    path = tmp_path / "colors.png"
    write_png(path, depth, color_type, row, key)
    project = DatasetProject.create(tmp_path / "draft")
    source, = project.scan_crop_sources([path])
    rendered = load_crop_preview(source, "#234567")
    for x, pixel in enumerate(expected):
        assert rendered.getpixel((x, 0)) == ((pixel,) * 3 if isinstance(pixel, int) else pixel)


@pytest.mark.parametrize("fit,background", [("pad", "#234567"), ("crop", "#000000")])
@pytest.mark.parametrize("review", [False, True])
def test_oriented_profiled_color_key_matches_final_png(tmp_path, fit, background, review):
    path = tmp_path / "art.png"
    original = Image.new("RGB", (1024, 1024), (246, 0, 197))
    original.paste((245, 0, 197), (512, 0, 1024, 1024))
    orientation = Image.Exif()
    orientation[274] = 6
    srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    original.save(path, transparency=(246, 0, 197), exif=orientation, icc_profile=srgb)
    before = path.read_bytes()
    project = DatasetProject.create(tmp_path / "draft")
    source, = project.scan_crop_sources([path])
    preview = load_crop_preview(source, background)
    assert preview.getpixel((800, 256)) == (PAD if fit == "pad" else (0, 0, 0))
    assert preview.getpixel((200, 800)) == (245, 0, 197)
    if review:
        crop = ApprovedCrop(source, (0, 0, *source.size), source.size)
        entry, = project.import_approved_crops([crop], fit=fit, background=background)
    else:
        entry, = project.import_images([path], fit=fit, background=background)
    with Image.open(project.image_path(entry.id)) as result:
        assert result.mode == "RGB" and result.tobytes() == preview.tobytes()
        assert not result.info
    assert path.read_bytes() == before


@pytest.mark.parametrize("mode", ["P", "RGBA"])
def test_partial_palette_and_channel_alpha(tmp_path, mode):
    path = tmp_path / "alpha.png"
    image = Image.new(mode, (1, 1))
    if mode == "P":
        image.putpalette([100, 150, 200] * 256)
        image.save(path, transparency=bytes([128]))
    else:
        image.putpixel((0, 0), (100, 150, 200, 128))
        image.save(path)
    project = DatasetProject.create(tmp_path / "draft")
    source, = project.scan_crop_sources([path])
    assert load_crop_preview(source, "#000000").getpixel((0, 0)) == (50, 75, 100)
