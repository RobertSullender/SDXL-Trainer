"""Non-destructive image preparation and sealed, verifiable dataset snapshots."""
from __future__ import annotations

from contextlib import ExitStack, suppress
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from functools import cache
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import unicodedata
from typing import Any, Callable, Iterable

from PIL import ExifTags, Image, ImageCms, ImageColor, ImageOps

from .tokens import TokenCounter
from .caption_policy import (
    LABELS, POLICY_VERSION, CaptionDocument, caption_format, has_section_headers, parse_caption,
    prepare_import_caption, validate_caption,
)

# Conventional SDXL ~one-megapixel aspect buckets. Both dimensions divide by 64.
BUCKETS: tuple[tuple[int, int], ...] = (
    (512, 2048), (576, 1792), (640, 1664), (704, 1472), (768, 1344),
    (832, 1216), (896, 1152), (960, 1088), (1024, 1024),
    (1088, 960), (1152, 896), (1216, 832), (1344, 768), (1472, 704),
    (1664, 640), (1792, 576), (2048, 512),
)
SUPPORTED_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"})
_SCHEMA = 1
_NAME = re.compile(r"Img-([1-9][0-9]*)\.png\Z")
_REVISION_NAME = re.compile(r"Dataset-([1-9][0-9]*)\Z")
_BUCKET_SUFFIX = re.compile(r":([1-9][0-9]*)X([1-9][0-9]*)\Z")


def _named_buckets(revision: Path) -> list[tuple[int, int, Path]]:
    buckets = [(int(match.group(1)), int(match.group(2)), path) for path in revision.iterdir()
               if (match := _BUCKET_SUFFIX.search(path.name))]
    return sorted(buckets)


def validate_project_name(name: str) -> str:
    """Return a readable folder name without allowing paths or hidden controls."""
    if not isinstance(name, str):
        raise ValueError("Project name must be text.")
    if any(char in "/\\" or unicodedata.category(char).startswith("C") for char in name):
        raise ValueError("Project names cannot contain slashes, backslashes or control characters.")
    name = name.strip()
    if name in {"", ".", ".."}:
        raise ValueError("Enter a project name other than a dot or two dots.")
    if len(name) > 200 or len(name.encode("utf-8")) > 255:
        raise ValueError("Project name is too long. Use up to 200 characters and 255 UTF-8 bytes.")
    return name


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def nearest_bucket(width: int, height: int) -> tuple[int, int]:
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive.")
    ratio = width / height
    return min(BUCKETS, key=lambda b: abs(math.log(ratio / (b[0] / b[1]))))


def _atomic_text(path: Path, text: str) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _write_json(path: Path, value: Any) -> None:
    _atomic_text(path, json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def _safe_child(root: Path, filename: str) -> Path:
    if Path(filename).name != filename or filename in {"", ".", ".."}:
        raise ValueError(f"Unsafe dataset filename: {filename!r}")
    path = root / filename
    if path.is_symlink() or path.resolve().parent != root.resolve():
        raise ValueError(f"Dataset file must be a regular local file: {filename}")
    return path


def _read_caption_sidecar(source: Path) -> str:
    """An absent or unusable sidecar never disqualifies its image."""
    path = source.with_suffix(".txt")
    try:
        # Opening without following links and in nonblocking mode also handles
        # a sidecar replaced with a link or FIFO while the import is running.
        if not stat.S_ISREG(path.lstat().st_mode):
            return ""
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return ""
            with os.fdopen(fd, "rb", closefd=False) as stream:
                return stream.read().decode("utf-8-sig")
        finally:
            os.close(fd)
    except (OSError, UnicodeError):
        return ""


def _verify_training_image(path: Path, width: int, height: int) -> None:
    with Image.open(path) as image:
        if image.format != "PNG" or image.mode != "RGB" or image.size != (width, height):
            raise ValueError(f"Invalid training image: {path.name}")
        if image.size not in BUCKETS:
            raise ValueError("Training image is not a supported SDXL bucket.")


class UpscalingRequired(Exception):
    """The selected fit would enlarge the image to its bucket."""


@dataclass(frozen=True)
class CropSource:
    path: Path
    width: int
    height: int
    identity: tuple[int, ...]

    @property
    def size(self) -> tuple[int, int]:
        return self.width, self.height


@dataclass(frozen=True)
class ApprovedCrop:
    source: CropSource
    box: tuple[int, int, int, int]
    bucket: tuple[int, int] | None = None


def _source_identity(file_stat: os.stat_result) -> tuple[int, ...]:
    return (file_stat.st_dev, file_stat.st_ino, file_stat.st_size, file_stat.st_mtime_ns, file_stat.st_ctime_ns)


def _source_changed(path: Path) -> ValueError:
    return ValueError(f"Source changed or disappeared after crop review: {path}. Review the import again.")


def _assert_crop_source_current(source: CropSource) -> None:
    try:
        current = source.path.lstat()
    except OSError as exc:
        raise _source_changed(source.path) from exc
    if not stat.S_ISREG(current.st_mode) or _source_identity(current) != source.identity:
        raise _source_changed(source.path)


def _inspect_crop_source(path: Path) -> CropSource:
    try:
        before = path.stat()
    except OSError as exc:
        raise ValueError(f"Could not access source image {path}: {exc}") from exc
    if not stat.S_ISREG(before.st_mode):
        raise ValueError(f"Expected a regular image file: {path}")
    try:
        with Image.open(path) as opened:
            _check_single_image(opened, path)
            if opened.format == "TIFF":
                # TIFF readers apply orientation at different stages across Pillow versions.
                opened.load()
            orientation = opened.getexif().get(ExifTags.Base.Orientation, 1)
            width, height = opened.size
            if orientation in (5, 6, 7, 8):
                width, height = height, width
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Could not review source image {path}: {exc}") from exc
    source = CropSource(path, width, height, _source_identity(before))
    _assert_crop_source_current(source)
    return source


def _background_color(background: str) -> tuple[int, int, int]:
    color = ImageColor.getrgb(background)
    if len(color) != 3:
        raise ValueError("Background must be an opaque RGB color.")
    return color


def _check_single_image(opened: Image.Image, source: Path) -> None:
    if getattr(opened, "n_frames", 1) != 1:
        raise ValueError(f"Animated/multi-page input is not supported: {source.name}")


def _decode_source_image(opened: Image.Image, source: Path, color: tuple[int, int, int]) -> Image.Image:
    _check_single_image(opened, source)
    opened.load()
    profile = opened.info.get("icc_profile")
    oriented = ImageOps.exif_transpose(opened)
    alpha = oriented.getchannel("A") if "A" in oriented.getbands() else None
    if oriented.mode == "P" and "transparency" in oriented.info:
        alpha = oriented.convert("RGBA").getchannel("A")
    if profile:
        try:
            color_image = oriented.convert("RGB") if oriented.mode in {"RGBA", "P"} else oriented
            rgb = ImageCms.profileToProfile(color_image, ImageCms.ImageCmsProfile(io.BytesIO(profile)),
                                            ImageCms.createProfile("sRGB"), outputMode="RGB")
        except (ImageCms.PyCMSError, OSError, ValueError) as exc:
            raise ValueError(f"Cannot safely convert embedded color profile in {source.name}: {exc}") from exc
    else:
        rgb = oriented.convert("RGB")
    if alpha is not None:
        canvas = Image.new("RGB", rgb.size, color)
        canvas.paste(rgb, mask=alpha)
        rgb = canvas
    return rgb


def _decode_crop_source(source: CropSource, color: tuple[int, int, int]) -> Image.Image:
    _assert_crop_source_current(source)
    try:
        stream = source.path.open("rb")
    except OSError as exc:
        raise _source_changed(source.path) from exc
    with stream:
        if _source_identity(os.fstat(stream.fileno())) != source.identity:
            raise _source_changed(source.path)
        try:
            with Image.open(stream) as opened:
                rgb = _decode_source_image(opened, source.path, color)
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            _assert_crop_source_current(source)
            raise ValueError(f"Could not decode source image {source.path}: {exc}") from exc
    _assert_crop_source_current(source)
    if rgb.size != source.size:
        raise _source_changed(source.path)
    return rgb


def load_crop_preview(source: CropSource, background: str) -> Image.Image:
    """Load sRGB pixels in the same orientation and colors used during import."""
    return _decode_crop_source(source, _background_color(background))


def _bucket_fit(size: tuple[int, int], fit: str,
                bucket: tuple[int, int] | None) -> tuple[tuple[int, int], float]:
    if fit not in {"crop", "pad"}:
        raise ValueError("Fit must be 'crop' or 'pad'.")
    if bucket is not None and (bucket not in BUCKETS or any(type(value) is not int for value in bucket)):
        raise ValueError("Select a supported SDXL resolution bucket.")
    width, height = size
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive.")
    target = nearest_bucket(width, height) if bucket is None else bucket
    scale = (max if fit == "crop" else min)(target[0] / width, target[1] / height)
    return target, scale


def crop_requires_upscaling(size: tuple[int, int], fit: str, bucket: tuple[int, int] | None = None) -> bool:
    return _bucket_fit(size, fit, bucket)[1] > 1


def _validate_crop_box(size: tuple[int, int], box: tuple[int, int, int, int]) -> None:
    if len(box) != 4 or any(type(value) is not int for value in box):
        raise ValueError("Crop coordinates must be whole pixels.")
    left, top, right, bottom = box
    if not (0 <= left < right <= size[0] and 0 <= top < bottom <= size[1]):
        raise ValueError("Crop must be inside the oriented source image.")


def _apply_source_crop(rgb: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    _validate_crop_box(rgb.size, box)
    return rgb if box == (0, 0, *rgb.size) else rgb.crop(box)


def _fit_to_bucket(rgb: Image.Image, fit: str, color: tuple[int, int, int], *,
                   bucket: tuple[int, int] | None, allow_upscale: bool,
                   manual_crop: bool) -> tuple[Image.Image, list[int]]:
    target, scale = _bucket_fit(rgb.size, fit, bucket)
    if not allow_upscale and scale > 1:
        raise UpscalingRequired
    if fit == "crop":
        size = (max(target[0], round(rgb.width * scale)), max(target[1], round(rgb.height * scale)))
        left, top = (size[0] - target[0]) // 2, (size[1] - target[1]) // 2
        right, bottom = left + target[0], top + target[1]
        if manual_crop and size[0] * size[1] > 4 * target[0] * target[1]:
            # A narrow strip or a far-off bucket can make the resized image
            # enormous. Resample just the retained center in source coordinates.
            x_scale, y_scale = rgb.width / size[0], rgb.height / size[1]
            box = (left * x_scale, top * y_scale, right * x_scale, bottom * y_scale)
            processed = rgb.resize(target, Image.Resampling.LANCZOS, box=box)
        else:
            resized = rgb.resize(size, Image.Resampling.LANCZOS)
            processed = resized.crop((left, top, right, bottom))
        return processed, [top, left]
    size = (max(1, min(target[0], round(rgb.width * scale))),
            max(1, min(target[1], round(rgb.height * scale))))
    resized = rgb.resize(size, Image.Resampling.LANCZOS)
    processed = Image.new("RGB", target, color)
    processed.paste(resized, ((target[0] - size[0]) // 2, (target[1] - size[1]) // 2))
    return processed, [0, 0]


def crop_training_preview(rgb: Image.Image, box: tuple[int, int, int, int], fit: str,
                          background: str, *, bucket: tuple[int, int] | None = None,
                          allow_upscale: bool = True) -> Image.Image:
    """Render the exact trainable pixels for the selected crop and bucket."""
    cropped = _apply_source_crop(rgb, box)
    return _fit_to_bucket(cropped, fit, _background_color(background), bucket=bucket,
                          allow_upscale=allow_upscale, manual_crop=True)[0]


def _prepare_image(source: Path, destination: Path, fit: str, background: str,
                   *, allow_upscale: bool = True, approved_crop: ApprovedCrop | None = None) -> dict[str, Any]:
    color = _background_color(background)
    if approved_crop is None:
        with Image.open(source) as opened:
            rgb = _decode_source_image(opened, source, color)
        bucket = None
    else:
        rgb = _apply_source_crop(_decode_crop_source(approved_crop.source, color), approved_crop.box)
        bucket = approved_crop.bucket
    # The intentional crop becomes the input to SDXL's bucket-size conditioning.
    original_size = list(rgb.size)
    processed, crop_top_left = _fit_to_bucket(rgb, fit, color, bucket=bucket, allow_upscale=allow_upscale,
                                             manual_crop=approved_crop is not None)
    # A fresh pixel-only image prevents EXIF, text, ICC, GPS and other metadata leakage.
    clean = Image.frombytes("RGB", processed.size, processed.tobytes())
    clean.save(destination, "PNG", compress_level=6)
    return {"width": clean.width, "height": clean.height, "original_size": original_size,
            "crop_top_left": crop_top_left, "fit": fit, "background": background}


@dataclass
class DatasetEntry:
    id: int
    image: str
    caption: str
    width: int
    height: int
    original_size: list[int]
    crop_top_left: list[int]
    fit: str
    source: str
    image_sha256: str
    background: str = "#000000"
    caption_incomplete_reason: str = ""
    caption_reference_id: str = ""
    crop_review_id: str = ""
    source_crop_box: list[int] | None = None
    source_identity: list[int] | None = None
    caption_locked: bool = False


class CaptionTrimRequired(ValueError):
    """An unlocked caption needs the user's approval to shorten its text."""


class DatasetProject:
    def __init__(self, root: Path, entries: list[DatasetEntry], next_image_id: int | None = None,
                 caption_policy: str = "both"):
        self.root = root
        self.entries = entries
        if not isinstance(caption_policy, str) or caption_policy not in LABELS:
            raise ValueError(f"Unknown caption policy: {caption_policy!r}")
        self.caption_policy = caption_policy
        self.caption_counter: TokenCounter | None = None
        self.legacy_plain_captions = False
        minimum = max((entry.id for entry in entries), default=0) + 1
        if next_image_id is not None and (type(next_image_id) is not int or next_image_id < minimum):
            raise ValueError("Invalid next image number in project.")
        self.next_image_id = next_image_id if next_image_id is not None else minimum

    @property
    def image_dir(self) -> Path:
        return self.root / "images"

    @classmethod
    def create(cls, root: str | Path) -> "DatasetProject":
        root = Path(root).expanduser().resolve()
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise ValueError("Create a project in a new or empty folder; existing files are never replaced.")
        root.mkdir(parents=True, exist_ok=True)
        (root / "images").mkdir()
        project = cls(root, [])
        project.save()
        return project

    @classmethod
    def open(cls, root: str | Path) -> "DatasetProject":
        root = Path(root).expanduser().resolve(strict=True)
        data = json.loads((root / "project.json").read_text(encoding="utf-8"))
        if data.get("schema_version") != _SCHEMA or data.get("kind") != "sdxl-trainer-draft":
            raise ValueError("This folder is not a supported SDXL-Trainer draft project.")
        entries = [DatasetEntry(**item) for item in data["entries"]]
        saved_policy = data.get("caption_policy", "standard")
        project = cls(root, entries, data.get("next_image_id"), "both" if saved_policy == "standard" else saved_policy)
        project.legacy_plain_captions = saved_policy == "standard" or data.get("legacy_plain_captions") is True
        project._validate_entries()
        return project

    def _validate_entries(self) -> None:
        if self.image_dir.is_symlink() or not self.image_dir.is_dir():
            raise ValueError("Project images folder must be a real directory.")
        ids = set()
        reference_ids = set()
        review_ids = set()
        for entry in self.entries:
            if type(entry.caption_locked) is not bool:
                raise ValueError("Caption lock status must be true or false.")
            if not isinstance(entry.caption_incomplete_reason, str):
                raise ValueError("Invalid incomplete-caption status in project.")
            reference_id = entry.caption_reference_id
            if (not isinstance(reference_id, str) or (reference_id and
                    (not re.fullmatch(r"[0-9a-f]{32}", reference_id) or reference_id in reference_ids))):
                raise ValueError("Invalid or duplicate caption reference identity in project.")
            if reference_id:
                reference_ids.add(reference_id)
            review_id = entry.crop_review_id
            if (not isinstance(review_id, str) or (review_id and
                    (not re.fullmatch(r"[0-9a-f]{32}", review_id) or review_id in review_ids))):
                raise ValueError("Invalid or duplicate crop review identity in project.")
            if review_id:
                review_ids.add(review_id)
            if entry.source_identity is not None and (not isinstance(entry.source_identity, list)
                    or len(entry.source_identity) != 5 or any(type(value) is not int for value in entry.source_identity)):
                raise ValueError("Invalid source image identity in project.")
            box = entry.source_crop_box
            if box is not None and (not isinstance(box, list) or len(box) != 4
                    or any(type(value) is not int for value in box)
                    or not (0 <= box[0] < box[2] and 0 <= box[1] < box[3])):
                raise ValueError("Invalid original crop coordinates in project.")
            if entry.id in ids or entry.id <= 0:
                raise ValueError("Duplicate or invalid image number in project.")
            ids.add(entry.id)
            if entry.image != f"Img-{entry.id}.png" or entry.caption != f"Img-{entry.id}.txt":
                raise ValueError("Image and caption names do not match their image number.")
            for filename in (entry.image, entry.caption):
                if not _safe_child(self.image_dir, filename).is_file():
                    raise ValueError(f"Missing project file: {filename}")

    def save(self) -> None:
        _write_json(self.root / "project.json", {"schema_version": _SCHEMA, "kind": "sdxl-trainer-draft",
                                               "next_image_id": self.next_image_id,
                                               "caption_policy": self.caption_policy,
                                               **({"legacy_plain_captions": True} if self.legacy_plain_captions else {}),
                                               "entries": [asdict(entry) for entry in self.entries]})

    def _import_source_files(self, paths: Iterable[str | Path], recursive: bool) -> list[Path]:
        files: list[Path] = []
        for value in paths:
            path = Path(value).expanduser().resolve(strict=True)
            if path == self.root or self.root in path.parents:
                raise ValueError("Import original files from outside the working project.")
            if path.is_dir():
                iterator = path.rglob("*") if recursive else path.iterdir()
                files.extend(sorted(p.resolve() for p in iterator
                                    if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
                                    and self.root not in p.resolve().parents))
            elif path.suffix.lower() in SUPPORTED_EXTENSIONS:
                files.append(path)
            else:
                raise ValueError(f"Unsupported image type: {path.name}")
        files = list(dict.fromkeys(files))
        if not files:
            raise ValueError("No supported image files were selected.")
        return files

    def scan_crop_sources(self, paths: Iterable[str | Path], recursive: bool = False, *,
                          on_source: Callable[[int, int], None] | None = None) -> list[CropSource]:
        """Discover sources in normal import order and record their oriented sizes."""
        files = self._import_source_files(paths, recursive)
        sources = []
        for index, path in enumerate(files, 1):
            if on_source is not None:
                on_source(index, len(files))
            sources.append(_inspect_crop_source(path))
        return sources

    def import_images(self, paths: Iterable[str | Path], fit: str = "crop", background: str = "#000000",
                      recursive: bool = False, *, allow_upscale: bool = True,
                      on_skip: Callable[[Path], None] | None = None,
                      get_caption_counter: Callable[[], TokenCounter | None] | None = None) -> list[DatasetEntry]:
        files = self._import_source_files(paths, recursive)
        return self._import_prepared_sources({path: None for path in files}, fit, background,
                                             allow_upscale=allow_upscale, on_skip=on_skip,
                                             get_caption_counter=get_caption_counter)

    def import_approved_crops(self, crops: Iterable[ApprovedCrop], fit: str = "crop", background: str = "#000000",
                              *, allow_upscale: bool = True,
                              on_skip: Callable[[Path], None] | None = None,
                              review_ids: dict[Path, str] | None = None,
                              get_caption_counter: Callable[[], TokenCounter | None] | None = None) -> list[DatasetEntry]:
        """Import only the supplied decisions, with whole-batch rollback on changed sources."""
        files = {}
        for crop in crops:
            source = crop.source
            _assert_crop_source_current(source)
            path = source.path.resolve()
            if self.root in path.parents or path == self.root:
                raise ValueError("Import original files from outside the working project.")
            if path in files:
                raise ValueError(f"More than one crop was approved for {path}.")
            _validate_crop_box(source.size, crop.box)
            files[path] = crop
        if not files:
            return []
        return self._import_prepared_sources(files, fit, background, allow_upscale=allow_upscale, on_skip=on_skip,
                                             review_ids=review_ids, get_caption_counter=get_caption_counter)

    def _import_prepared_sources(self, files: dict[Path, ApprovedCrop | None], fit: str, background: str, *,
                                 allow_upscale: bool, on_skip: Callable[[Path], None] | None,
                                 review_ids: dict[Path, str] | None = None,
                                 get_caption_counter: Callable[[], TokenCounter | None] | None = None) -> list[DatasetEntry]:
        if fit not in {"crop", "pad"}:
            raise ValueError("Fit must be 'crop' or 'pad'.")
        self._validate_entries()
        review_ids = {Path(path).resolve(): value for path, value in (review_ids or {}).items()}
        if any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{32}", value) for value in review_ids.values()):
            raise ValueError("Crop review identities must be valid identifiers.")
        existing_review_ids = {entry.crop_review_id for entry in self.entries if entry.crop_review_id}
        if len(set(review_ids.values())) != len(review_ids) or existing_review_ids.intersection(review_ids.values()):
            raise ValueError("This crop review image has already been imported.")
        numbers = [entry.id for entry in self.entries]
        numbers.extend(int(match.group(1)) for p in self.image_dir.iterdir()
                       if (match := _NAME.fullmatch(p.name)))
        next_id = max(self.next_image_id, max(numbers, default=0) + 1)
        imported: list[DatasetEntry] = []
        moved: list[Path] = []
        previous = list(self.entries)
        previous_next_id = self.next_image_id
        counter = self.caption_counter
        batch_counter = cache(get_caption_counter) if get_caption_counter is not None else None
        with tempfile.TemporaryDirectory(prefix=".import-", dir=self.root) as temporary:
            stage = Path(temporary)
            for source, approved_crop in files.items():
                identity = approved_crop.source.identity if approved_crop is not None else _source_identity(source.stat())
                entry_id = next_id + len(imported)
                image, caption = f"Img-{entry_id}.png", f"Img-{entry_id}.txt"
                if (self.image_dir / image).exists() or (self.image_dir / caption).exists():
                    raise ValueError("Image numbering collision; nothing was replaced.")
                try:
                    metadata = _prepare_image(source, stage / image, fit, background, allow_upscale=allow_upscale,
                                              approved_crop=approved_crop)
                except UpscalingRequired:
                    if on_skip is not None:
                        on_skip(source)
                    continue
                source_text = prepare_import_caption(_read_caption_sidecar(source), counter,
                                                     get_caption_counter=batch_counter)
                (stage / caption).write_text(source_text, encoding="utf-8", newline="\n")
                _assert_crop_source_current(CropSource(source, 0, 0, identity))
                imported.append(DatasetEntry(id=entry_id, image=image, caption=caption,
                                             source=str(source), image_sha256=sha256(stage / image),
                                             source_crop_box=list(approved_crop.box) if approved_crop else None,
                                             source_identity=list(identity), crop_review_id=review_ids.get(source.resolve(), ""),
                                             **metadata))
            if not imported:
                return []
            for entry in imported:
                approved_crop = files[Path(entry.source)]
                if approved_crop is not None:
                    _assert_crop_source_current(approved_crop.source)
            try:
                for entry in imported:
                    for name in (entry.image, entry.caption):
                        target = _safe_child(self.image_dir, name)
                        # Hard-link publication is atomic and refuses to replace an existing file.
                        os.link(stage / name, target)
                        moved.append(target)
                self.entries.extend(imported)
                self.next_image_id = next_id + len(imported)
                self.save()
            except BaseException:
                self.entries = previous
                self.next_image_id = previous_next_id
                for path in moved:
                    path.unlink(missing_ok=True)
                raise
        return imported

    def recrop_image(self, entry_id: int, crop: ApprovedCrop, fit: str | None = None,
                     background: str | None = None, *, allow_upscale: bool = True) -> bool:
        """Re-crop the original pixels while keeping the current draft caption.

        If saving fails, restore the prior draft PNG and crop metadata.
        """
        self._validate_entries()
        entry = self._entry(entry_id)
        if entry.caption_locked:
            raise ValueError(f"Unlock the caption for {entry.image} before re-cropping it.")
        source = crop.source.path.resolve()
        if source == self.root or self.root in source.parents:
            raise ValueError("Re-crop from the original file outside the working project.")
        _assert_crop_source_current(crop.source)
        _validate_crop_box(crop.source.size, crop.box)
        image = self.image_path(entry_id)
        manifest = self.root / "project.json"
        if manifest.is_symlink() or not manifest.is_file():
            raise ValueError("Project metadata must be a regular local file.")
        if sha256(image) != entry.image_sha256:
            raise ValueError("Draft image changed outside the application. Restore it before re-cropping.")
        stage = Path(tempfile.mkdtemp(prefix=".recrop-", dir=self.root))
        keep_stage = False
        old_entries = list(self.entries)
        backed_up = []
        try:
            metadata = _prepare_image(source, stage / "new.png", fit or entry.fit,
                                      entry.background if background is None else background,
                                      allow_upscale=allow_upscale, approved_crop=crop)
            _assert_crop_source_current(crop.source)
            new_hash = sha256(stage / "new.png")
            changed = new_hash != entry.image_sha256
            updated = replace(entry, source=str(source), image_sha256=new_hash,
                              source_crop_box=list(crop.box), source_identity=list(crop.source.identity),
                              **metadata)
            for path, name in ((image, "image.before"), (manifest, "project.before")):
                os.link(path, stage / name, follow_symlinks=False)
                backed_up.append((path, stage / name))
            try:
                os.replace(stage / "new.png", image)
                self.entries = [updated if candidate.id == entry_id else candidate for candidate in self.entries]
                self.save()
            except BaseException as exc:
                self.entries = old_entries
                try:
                    for path, backup in backed_up:
                        os.replace(backup, path)
                except BaseException as rollback_exc:
                    keep_stage = True
                    raise RuntimeError(f"Re-crop failed and recovery files remain in {stage}: {rollback_exc}") from exc
                raise
            return changed
        finally:
            if not keep_stage:
                shutil.rmtree(stage, ignore_errors=True)

    def _entry(self, entry_id: int) -> DatasetEntry:
        for entry in self.entries:
            if entry.id == entry_id:
                return entry
        raise ValueError(f"Unknown image number: {entry_id}")

    def image_path(self, entry_id: int) -> Path:
        return _safe_child(self.image_dir, self._entry(entry_id).image)

    def caption_text(self, entry_id: int) -> str:
        return self._entry_caption_text(self._entry(entry_id))

    def _entry_caption_text(self, entry: DatasetEntry) -> str:
        text = _safe_child(self.image_dir, entry.caption).read_text(encoding="utf-8")
        if self.legacy_plain_captions and not has_section_headers(text):
            return CaptionDocument(description=text).serialize("both")
        return text

    def caption_document(self, entry_id: int) -> CaptionDocument:
        return self.caption_document_for_entry(self._entry(entry_id))

    def caption_document_for_entry(self, entry: DatasetEntry) -> CaptionDocument:
        return parse_caption(self._entry_caption_text(entry), self.caption_policy)

    def caption_body(self, entry_id: int, target: str | None = None) -> str:
        return self.caption_document(entry_id).body(self._caption_targets(target)[0])

    def _caption_targets(self, target: str | None = None) -> tuple[str, ...]:
        if target is None or target == "both":
            return ("description", "tags")
        if target not in {"description", "tags"}:
            raise ValueError(f"Unknown caption target: {target!r}.")
        return (target,)

    def _validated_caption_text(self, text: str) -> str:
        return parse_caption(text, self.caption_policy).serialize(self.caption_policy)

    def save_caption_body(self, entry_id: int, target: str, text: str) -> None:
        targets = self._caption_targets(target)
        if len(targets) != 1:
            raise ValueError("Choose one caption field for manual editing.")
        document = self.caption_document(entry_id).with_body(targets[0], text)
        self.save_caption(entry_id, document.serialize(self.caption_policy))

    def change_caption_policy(self, policy: str) -> None:
        """Retain older structured project preferences without rewriting captions."""
        if policy not in LABELS:
            raise ValueError(f"Unknown caption policy: {policy!r}")
        if policy != self.caption_policy:
            previous = self.caption_policy
            self.caption_policy = policy
            try:
                self.save()
            except BaseException:
                self.caption_policy = previous
                raise

    def set_caption_locked(self, entry_id: int, locked: bool, *, approve_trim: bool = False) -> None:
        """Lock a complete pair, shortening overflowing sections only with approval."""
        if type(locked) is not bool:
            raise ValueError("Caption lock status must be true or false.")
        entry = self._entry(entry_id)
        previous = entry.caption_locked
        if previous == locked:
            return
        shortened = None
        if locked:
            document = self.caption_document(entry_id)
            if not (document.description.strip() and document.tags.strip()):
                raise ValueError("Fill both Description and Tags before locking editing.")
            counter = self.caption_counter
            if counter is None:
                raise ValueError("Load both SDXL tokenizers to check caption length before locking.")
            counts = {name: counter.count(document.body(name)) for name in ("description", "tags")}
            overflowing = [name for name, count in counts.items() if not count.valid]
            if overflowing and not approve_trim:
                details = "\n".join(f"{name.title()} · CLIP-L {counts[name].clip_l}/77 · CLIP-G {counts[name].clip_g}/77"
                                    for name in overflowing)
                raise CaptionTrimRequired(f"{entry.image} exceeds the 77-token limit.\n\n{details}")
            if overflowing:
                for name in overflowing:
                    document = document.with_body(name, counter.truncate(document.body(name)))
                validate_caption(document, self.caption_policy, counter)
                shortened = document.serialize(self.caption_policy)

        with ExitStack() as staging:
            if shortened is not None:
                # Publish shortened content only after the lock is durable.
                # Even if the app stops between writes the original survives.
                path = _safe_child(self.image_dir, entry.caption)
                folder = staging.enter_context(tempfile.TemporaryDirectory(prefix=".lock-caption-", dir=self.root))
                staged_caption = Path(folder) / path.name
                _atomic_text(staged_caption, shortened)
            entry.caption_locked = locked
            try:
                self.save()
            except BaseException:
                entry.caption_locked = previous
                raise
            if shortened is not None:
                try:
                    os.replace(staged_caption, path)
                except BaseException:
                    entry.caption_locked = previous
                    self.save()
                    raise

    def save_caption(self, entry_id: int, text: str) -> None:
        if not isinstance(text, str) or "\0" in text:
            raise ValueError("Caption must be UTF-8 text without NUL characters.")
        entry = self._entry(entry_id)
        path = _safe_child(self.image_dir, entry.caption)
        text = self._validated_caption_text(text)
        previous = self.caption_text(entry_id)
        changed = previous != text
        if changed:
            if entry.caption_locked:
                raise ValueError(f"Unlock the caption for {entry.image} before editing it.")
            before = parse_caption(previous, self.caption_policy)
            after = parse_caption(text, self.caption_policy)
            sections = ("description", "tags")
            reviewed = {section for section in sections if before.body(section) != after.body(section)}
            reason = self._caption_incomplete_after_review(entry, reviewed)
            _atomic_text(path, text)
            self._set_caption_incomplete(entry, reason)

    def _caption_entries(self, image_ids: Iterable[int] | None) -> list[DatasetEntry]:
        if image_ids is None:
            return self.entries
        selected = set()
        known = {entry.id for entry in self.entries}
        for image_id in image_ids:
            if type(image_id) is not int or image_id not in known:
                raise ValueError(f"Unknown image number: {image_id}")
            selected.add(image_id)
        return [entry for entry in self.entries if entry.id in selected]

    def count_empty_captions(self, *, image_ids: Iterable[int] | None = None,
                             target: str | None = None) -> int:
        targets = self._caption_targets(target)
        return sum(
            any(not self.caption_document(entry.id).body(section).strip() for section in targets)
            for entry in self._caption_entries(image_ids)
            if not entry.caption_locked
        )

    def apply_bulk_caption(self, text: str, *, prepend: bool = False, only_empty: bool = False,
                           append: bool = False, image_ids: Iterable[int] | None = None,
                           target: str | None = None) -> int:
        """Apply manual text to all or selected draft captions."""
        if not isinstance(text, str) or "\0" in text:
            raise ValueError("Caption must be UTF-8 text without NUL characters.")
        if sum((prepend, only_empty, append)) > 1:
            raise ValueError("Choose one bulk caption operation.")
        text = text.strip()
        if prepend:
            text = text.rstrip(",").rstrip()
        if append:
            text = re.sub(r"^[,\s]+|[,\s]+$", "", text)
        if not text:
            raise ValueError("Enter caption text to apply to the draft.")

        targets = self._caption_targets(target)

        def edit_body(current):
            stripped = current.strip()
            if only_empty and stripped:
                return current, False
            if prepend and stripped:
                existing = current.lstrip()
                if stripped == text or existing.startswith(text + ","):
                    return current, False
                return f"{text}, {existing}", False
            if append and stripped:
                existing = re.sub(r"[,\s]+$", "", current)
                prefix = existing[:-len(text)].rstrip()
                if existing.endswith(text) and (not prefix or prefix.endswith(",")):
                    return current, False
                updated = f"{existing}, {text}" if existing else text
                return updated, False
            return text, not (prepend or append)

        def edit(entry, current):
            document = parse_caption(current, self.caption_policy)
            reviewed = set()
            for section in targets:
                body = document.body(section)
                updated, replaces_body = edit_body(body)
                if updated != body:
                    document = document.with_body(section, updated)
                if replaces_body:
                    reviewed.add(section)
            return document.serialize(self.caption_policy), self._caption_incomplete_after_review(entry, reviewed)

        return self._edit_captions(edit, image_ids)

    def clear_captions(self, image_ids: Iterable[int], *, target: str | None = None) -> int:
        """Empty selected bodies, acknowledging only their own incomplete flags."""
        targets = self._caption_targets(target)
        def edit(entry, current):
            document = parse_caption(current, self.caption_policy)
            for section in targets:
                document = document.with_body(section, "")
            return document.serialize(self.caption_policy), self._caption_incomplete_after_review(entry, targets)
        return self._edit_captions(edit, image_ids)

    def _edit_captions(self, edit: Callable[[DatasetEntry, str], tuple[str, str]],
                       image_ids: Iterable[int] | None) -> int:
        entries = [entry for entry in self._caption_entries(image_ids) if not entry.caption_locked]
        if not entries:
            return 0
        self._validate_entries()
        updates = []
        for entry in entries:
            path = _safe_child(self.image_dir, entry.caption)
            current = self.caption_text(entry.id)
            updated, reason = edit(entry, current)
            updated = self._validated_caption_text(updated)
            if updated != current or reason != entry.caption_incomplete_reason:
                updates.append((entry, path, updated if updated != current else None, reason))
        if not updates:
            return 0

        stage = Path(tempfile.mkdtemp(prefix=".bulk-caption-", dir=self.root))
        published = []
        previous_reasons = []
        keep_stage = False
        try:
            for _, path, updated, _ in updates:
                if updated is not None:
                    _atomic_text(stage / f"new-{path.name}", updated)
                    os.link(path, stage / path.name, follow_symlinks=False)
            for entry, path, updated, reason in updates:
                if updated is not None:
                    os.replace(stage / f"new-{path.name}", path)
                    published.append(path)
                if reason != entry.caption_incomplete_reason:
                    previous_reasons.append((entry, entry.caption_incomplete_reason))
                    entry.caption_incomplete_reason = reason
            if previous_reasons:
                self.save()
        except BaseException as exc:
            for entry, reason in previous_reasons:
                entry.caption_incomplete_reason = reason
            try:
                for path in reversed(published):
                    os.replace(stage / path.name, path)
            except BaseException as rollback_exc:
                keep_stage = True
                raise RuntimeError(f"Caption update failed and recovery files remain in {stage}: {rollback_exc}") from exc
            raise
        finally:
            if not keep_stage:
                shutil.rmtree(stage)
        return len(updates)

    def _set_caption_incomplete(self, entry: DatasetEntry, reason: str) -> None:
        old = entry.caption_incomplete_reason
        if old == reason:
            return
        entry.caption_incomplete_reason = reason
        try:
            self.save()
        except BaseException:
            entry.caption_incomplete_reason = old
            raise

    def _caption_incomplete_after_review(self, entry: DatasetEntry, reviewed: Iterable[str],
                                         additional: str = "") -> str:
        """Keep warnings for untouched bodies until those bodies are reviewed.

        Explicit replacement/clearing or a manual body edit acknowledges that
        body's section-prefixed warning. Unassigned warnings require reviewing
        every required body together. Adding text and trimming do not acknowledge
        existing warnings. This also covers older, unassigned status strings.
        """
        if not isinstance(additional, str) or "\0" in additional:
            raise ValueError("Caption status must be text without NUL characters.")
        reviewed = set(reviewed)
        available = {"description", "tags"}
        reviewed_all = available <= reviewed
        reasons = []
        for fragment in entry.caption_incomplete_reason.split("; "):
            section, separator, _ = fragment.partition(":")
            section = section.strip().casefold()
            if separator and section in available:
                keep = section not in reviewed
            else:
                keep = not reviewed_all
            if fragment and keep:
                reasons.append(fragment)
        reasons.extend(fragment for fragment in additional.split("; ") if fragment)
        return "; ".join(dict.fromkeys(reasons))

    def save_generated_bodies(self, entry_id: int, bodies: dict[str, str], incomplete_reason: str = "") -> None:
        """Commit all requested draft bodies together after structural validation."""
        entry = self._entry(entry_id)
        if entry.caption_locked:
            raise ValueError(f"Unlock the caption for {entry.image} before generating or refining it.")
        document = self.caption_document(entry_id)
        for section, text in bodies.items():
            if section not in self._caption_targets(section) or not isinstance(text, str):
                raise ValueError("Generated caption bodies must be text for a valid field.")
            document = document.with_body(section, text)
        reason = self._caption_incomplete_after_review(entry, bodies, incomplete_reason)
        self._commit_generated_caption(entry, document.serialize(self.caption_policy), reason)

    def save_generated_caption(self, entry_id: int, text: str, incomplete_reason: str = "", *,
                               target: str | None = None) -> None:
        """Save generated text without ever silently losing its partial status."""
        if not isinstance(text, str) or "\0" in text or not isinstance(incomplete_reason, str):
            raise ValueError("Caption and status must be text without NUL characters.")
        entry = self._entry(entry_id)
        if entry.caption_locked:
            raise ValueError(f"Unlock the caption for {entry.image} before generating or refining it.")
        if target is not None:
            targets = self._caption_targets(target)
            document = self.caption_document(entry_id)
            for section in targets:
                document = document.with_body(section, text)
            text = document.serialize(self.caption_policy)
        reviewed = self._caption_targets(target) if target is not None else (
            ("description", "tags"))
        reason = self._caption_incomplete_after_review(entry, reviewed, incomplete_reason)
        self._commit_generated_caption(entry, text, reason)

    def _commit_generated_caption(self, entry: DatasetEntry, text: str, incomplete_reason: str) -> None:
        text = self._validated_caption_text(text)
        path = _safe_child(self.image_dir, entry.caption)
        # Publish the warning first. If writing the caption is interrupted,
        # an extra warning is safe; an unmarked incomplete caption is not.
        pending_reason = "; ".join(dict.fromkeys(
            fragment for reason in (entry.caption_incomplete_reason, incomplete_reason)
            for fragment in reason.split("; ") if fragment))
        if pending_reason:
            self._set_caption_incomplete(entry, pending_reason)
        _atomic_text(path, text)
        self._set_caption_incomplete(entry, incomplete_reason)

    def incomplete_captions(self) -> list[DatasetEntry]:
        return [entry for entry in self.entries if entry.caption_incomplete_reason]

    def _finalized_folder(self) -> Path:
        folder = self.root / "finalized"
        if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
            raise ValueError("The project's finalized folder must be a real directory, not a symbolic link or file.")
        folder.mkdir(exist_ok=True)
        if folder.is_symlink() or not folder.is_dir() or folder.resolve().parent != self.root.resolve():
            raise ValueError("The project's finalized folder must be a real directory inside the project.")
        return folder

    @staticmethod
    def _next_revision(folder: Path) -> Path:
        entries = list(folder.iterdir())
        if any(path.is_symlink() for path in entries):
            raise ValueError("The finalized folder cannot contain symbolic links.")
        numbers = [int(match.group(1)) for path in entries if (match := _REVISION_NAME.fullmatch(path.name))]
        return folder / f"Dataset-{max(numbers, default=0) + 1}"

    def finalized_datasets(self, *, include_all: bool = False) -> tuple[Path, ...]:
        """List selectable snapshots and optional multi-bucket revisions, newest first."""
        folder = self.root / "finalized"
        if folder.is_symlink() or not folder.is_dir():
            return ()
        revisions = [(int(match.group(1)), path) for path in folder.iterdir()
                     if (match := _REVISION_NAME.fullmatch(path.name)) and not path.is_symlink() and path.is_dir()]
        datasets = []
        for _, revision in sorted(revisions, reverse=True):
            revision_manifest = revision / "manifest.json"
            if not revision_manifest.is_symlink() and revision_manifest.is_file():
                datasets.append(revision)
                continue
            named = _named_buckets(revision)
            buckets = []
            for _, _, path in named:
                if path.is_symlink() or not path.is_dir():
                    continue
                manifest = path / "manifest.json"
                if not manifest.is_symlink() and manifest.is_file():
                    buckets.append(path)
            if (include_all and len(buckets) >= 2 and len(buckets) == len(named)
                    and not revision_manifest.exists() and not revision_manifest.is_symlink()):
                datasets.append(revision)
            datasets.extend(buckets)
        return tuple(datasets)

    def finalize_in_project(self, token_counter: TokenCounter) -> Path:
        """Create the next sealed snapshot in this project's finalized folder.

        The editable draft remains available for further imports and edits. Each
        finalization publishes a new numbered snapshot so an existing training
        run can continue referring to the exact pixels and captions it used.
        """
        if token_counter is None:
            raise ValueError("Load the local SDXL tokenizers before finalizing a dataset.")
        self._validate_entries()
        if not self.entries:
            raise ValueError("Import and caption at least one image before finalizing.")
        folder = self._finalized_folder()

        while True:
            destination = self._next_revision(folder)
            try:
                return self.finalize(destination, token_counter)
            except FileExistsError as exc:
                # An independent finalization can claim this name after our scan.
                # Retry only that collision; never suppress unrelated I/O errors.
                if exc.filename is None or Path(exc.filename) != destination:
                    raise
            except ValueError as exc:
                # A competing finalizer can also win before finalize's initial
                # existence check. No existing snapshot is changed.
                if not str(exc).startswith("Export requires a new folder;") or not destination.exists():
                    raise

    def finalize_buckets_in_project(self, token_counter: TokenCounter) -> tuple[Path, ...]:
        """Publish one revision containing a sealed training dataset per populated bucket."""
        self._validate_finalization(token_counter)
        folder = self._finalized_folder()
        buckets: dict[tuple[int, int], list[DatasetEntry]] = {}
        for entry in self.entries:
            bucket = (entry.width, entry.height)
            if bucket not in BUCKETS:
                raise ValueError(f"{entry.image} has an unsupported SDXL bucket.")
            buckets.setdefault(bucket, []).append(entry)

        name_limit = os.pathconf(folder, "PC_NAME_MAX")
        names = []
        with tempfile.TemporaryDirectory(prefix=".dataset-", dir=folder) as temporary:
            stage = Path(temporary)
            for (width, height), entries in sorted(buckets.items()):
                suffix = f":{width}X{height}"
                stem = self.root.name
                # Leave the full resolution suffix intact on filesystems with
                # component limits, even for names with multibyte characters.
                while stem and 0 < name_limit < len(os.fsencode(stem + suffix)):
                    stem = stem[:-1]
                name = stem + suffix
                bucket_stage = stage / name
                bucket_stage.mkdir()
                self._write_snapshot(bucket_stage, entries, token_counter)
                names.append(name)

            while True:
                destination = self._next_revision(folder)
                try:
                    destination.mkdir()
                except FileExistsError:
                    continue
                try:
                    # Reserve an empty directory exclusively, then replace it in
                    # one rename so readers see all sealed buckets together.
                    stage.rename(destination)
                except BaseException:
                    with suppress(OSError):
                        destination.rmdir()
                    raise
                return tuple(destination / name for name in names)

    def _validate_finalization(self, token_counter: TokenCounter) -> None:
        if token_counter is None:
            raise ValueError("Load the local SDXL tokenizers before finalizing a dataset.")
        self._validate_entries()
        if not self.entries:
            raise ValueError("Import and caption at least one image before finalizing.")
        incomplete = self.incomplete_captions()
        if incomplete:
            names = "\n".join(f"{entry.image}: {entry.caption_incomplete_reason}" for entry in incomplete)
            raise ValueError("Review and edit or re-caption these incomplete captions before finalizing:\n\n" + names)
        errors = []
        for entry in self.entries:
            try:
                document = parse_caption(self.caption_text(entry.id), self.caption_policy)
                validate_caption(document, self.caption_policy, token_counter)
            except ValueError as exc:
                errors.append(f"{entry.caption}: {exc}")
        if errors:
            raise ValueError("Review these captions before finalizing:\n\n" + "\n".join(errors))

    def _write_snapshot(self, stage: Path, entries: Iterable[DatasetEntry], token_counter: TokenCounter) -> None:
        rows = []
        for entry in entries:
            image = _safe_child(self.image_dir, entry.image)
            if sha256(image) != entry.image_sha256:
                raise ValueError(f"{entry.image} changed after import. Reimport and recaption it.")
            caption = self.caption_text(entry.id)
            if not caption.strip():
                raise ValueError(f"{entry.caption} is empty. Review every caption before finalizing.")
            counts = token_counter.count(caption)
            document = parse_caption(caption, self.caption_policy)
            sections = validate_caption(document, self.caption_policy, token_counter)
            copy = stage / entry.image
            shutil.copyfile(image, copy)
            image_hash = sha256(copy)
            if image_hash != entry.image_sha256:
                raise ValueError(f"{entry.image} changed during export. Try again after reviewing it.")
            _verify_training_image(copy, entry.width, entry.height)
            (stage / entry.caption).write_text(caption, encoding="utf-8", newline="\n")
            row = asdict(entry)
            row.pop("source")  # A portable export must not disclose private source paths.
            row.pop("caption_incomplete_reason")
            row.pop("caption_reference_id")
            row.pop("crop_review_id")
            row.pop("source_crop_box")
            row.pop("source_identity")
            row.pop("caption_locked")
            row.update(image_sha256=image_hash, caption_sha256=sha256(stage / entry.caption),
                       tokens=counts.to_dict(), caption_sections={section: {
                           "tokens": section_counts.to_dict(),
                           "sha256": hashlib.sha256(document.body(section).encode("utf-8")).hexdigest(),
                       } for section, section_counts in sections.items()})
            rows.append(row)
        manifest = {"schema_version": _SCHEMA, "kind": "sdxl-trainer-dataset", "finalized": True,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "caption_format": caption_format(self.caption_policy),
                    "caption_policy_version": POLICY_VERSION,
                    "finalized_caption_policy": "both",
                    "tokenizers": token_counter.metadata, "entries": rows}
        _write_json(stage / "manifest.json", manifest)

    def finalize(self, destination: str | Path, token_counter: TokenCounter,
                 allow_long_captions: bool = True) -> Path:
        """Copy reviewed pixels and strict captions into a hashed snapshot.

        The historical allow_long_captions argument never permits overflow.
        """
        self._validate_finalization(token_counter)
        destination = Path(destination).expanduser().resolve()
        if destination.exists():
            raise ValueError("Export requires a new folder; finalized datasets are never overwritten.")
        if destination == self.root or destination in self.root.parents or self.image_dir in destination.parents:
            raise ValueError("Export to a new dataset folder outside the working images folder.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent))
        try:
            self._write_snapshot(stage, self.entries, token_counter)
            # rename refuses a nonempty destination; create the directory exclusively
            # first and publish individual files only after the complete stage is ready.
            destination.mkdir()
            try:
                # Publish the sealing manifest last. A partial/crashed export cannot
                # pass verify_finalized until every immutable file is present.
                for path in sorted(stage.iterdir(), key=lambda p: p.name == "manifest.json"):
                    os.replace(path, destination / path.name)
            except BaseException:
                shutil.rmtree(destination)
                raise
            return destination
        finally:
            shutil.rmtree(stage, ignore_errors=True)


def verify_finalized(root: str | Path) -> dict[str, Any]:
    """Validate every sealed file before training; do not trust a flag alone."""
    root = Path(root).expanduser().resolve(strict=True)
    manifest, _ = _verify_snapshot(root)
    return manifest


def _verify_snapshot(root: Path) -> tuple[dict[str, Any], str]:
    manifest_path = _safe_child(root, "manifest.json")
    encoded = manifest_path.read_bytes()
    manifest = json.loads(encoded.decode("utf-8"))
    if (not isinstance(manifest, dict) or manifest.get("schema_version") != _SCHEMA
            or manifest.get("kind") != "sdxl-trainer-dataset" or manifest.get("finalized") is not True
            or not isinstance(manifest.get("entries"), list) or not manifest["entries"]):
        raise ValueError("Select a finalized SDXL-Trainer dataset containing manifest.json.")
    policy = manifest.get("finalized_caption_policy")
    if (manifest.get("caption_policy_version") != POLICY_VERSION or not isinstance(policy, str) or (policy != "standard" and policy not in LABELS)
            or manifest.get("caption_format") != caption_format(policy)):
        raise ValueError("Dataset uses an unsupported caption policy. Review and re-finalize it with a strict caption mode.")
    seen: set[int] = set()
    for entry in manifest["entries"]:
        number = entry["id"]
        if not isinstance(number, int) or number <= 0 or number in seen:
            raise ValueError("Finalized manifest contains duplicate or invalid image numbers.")
        seen.add(number)
        if entry["image"] != f"Img-{number}.png" or entry["caption"] != f"Img-{number}.txt":
            raise ValueError("Finalized manifest contains inconsistent filenames.")
        for kind in ("image", "caption"):
            path = _safe_child(root, entry[kind])
            if not path.is_file() or sha256(path) != entry[f"{kind}_sha256"]:
                raise ValueError(f"Dataset integrity check failed: {entry[kind]}")
        for key in ("original_size", "crop_top_left"):
            value = entry.get(key)
            minimum = 1 if key == "original_size" else 0
            if (not isinstance(value, list) or len(value) != 2
                    or any(type(v) is not int or v < minimum for v in value)):
                raise ValueError(f"Invalid SDXL conditioning metadata: {key}")
        if entry.get("fit") not in {"crop", "pad"}:
            raise ValueError("Invalid image preparation mode in dataset.")
        _verify_training_image(root / entry["image"], entry["width"], entry["height"])
        caption = (root / entry["caption"]).read_text(encoding="utf-8")
        tokens = entry["tokens"]
        if not caption.strip() or not isinstance(tokens, dict) or any(
            type(tokens.get(k)) is not int or tokens[k] < 2 for k in ("clip_l", "clip_g")
        ):
            raise ValueError("Dataset has an empty caption or invalid token counts.")
        document = parse_caption(caption, policy)
        sections = entry.get("caption_sections")
        expected = ("standard",) if caption_format(policy) == "standard" else ("description", "tags")
        if not isinstance(sections, dict) or set(sections) != set(expected):
            raise ValueError(f"{entry['caption']}: missing or invalid section metadata.")
        for section in expected:
            body = document.body(section)
            metadata = sections[section]
            section_tokens = metadata.get("tokens") if isinstance(metadata, dict) else None
            if (not isinstance(section_tokens, dict) or any(
                    type(section_tokens.get(key)) is not int or not 2 <= section_tokens[key] <= 77
                    for key in ("clip_l", "clip_g"))
                    or metadata.get("sha256") != hashlib.sha256(body.encode("utf-8")).hexdigest()):
                raise ValueError(f"{entry['caption']}: invalid {section} token counts or body integrity.")
            if not body.strip():
                raise ValueError(f"{entry['caption']}: {section} is required in a finalized caption.")
    return manifest, hashlib.sha256(encoded).hexdigest()


def load_training_dataset(root: str | Path) -> tuple[dict[str, Any], str]:
    """Verify one sealed snapshot or read a revision's buckets as one dataset.

    The combined rows use paths relative to the revision and exist only in memory.
    A single snapshot keeps its manifest fingerprint for existing checkpoints.
    """
    root = Path(root).expanduser()
    manifest_path = root / "manifest.json"
    if not _REVISION_NAME.fullmatch(root.name) or manifest_path.exists() or manifest_path.is_symlink():
        return _verify_snapshot(root.resolve(strict=True))

    if root.is_symlink() or not root.is_dir():
        raise ValueError("The finalized dataset revision must be a real directory.")
    root = root.resolve(strict=True)
    buckets = _named_buckets(root)
    if not buckets:
        raise ValueError(f"No finalized aspect buckets in {root.name}. Select a sealed dataset or export revision.")

    tokenizers = None
    caption_metadata = None
    entries = []
    seen = set()
    identities = []
    for width, height, path in buckets:
        if path.is_symlink() or not path.is_dir():
            raise ValueError(f"Aspect bucket must be a real directory: {path.name}")
        try:
            manifest, fingerprint = _verify_snapshot(_safe_child(root, path.name))
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            raise ValueError(f"Invalid finalized aspect bucket {path.name}: {exc}") from exc
        recorded = manifest.get("tokenizers")
        if not isinstance(recorded, dict) or (tokenizers is not None and tokenizers != recorded):
            raise ValueError(f"Tokenizer metadata differs or is missing in aspect bucket {path.name}.")
        tokenizers = recorded
        current_caption_metadata = {key: manifest.get(key) for key in (
            "caption_format", "caption_policy_version", "finalized_caption_policy")}
        if caption_metadata is not None and caption_metadata != current_caption_metadata:
            raise ValueError(f"Caption metadata differs across aspect bucket {path.name}.")
        caption_metadata = current_caption_metadata
        identities.append((path.name, fingerprint))
        for entry in manifest["entries"]:
            if (entry["width"], entry["height"]) != (width, height):
                raise ValueError(f"Image dimensions do not match aspect bucket {path.name}.")
            if entry["id"] in seen:
                raise ValueError(f"Duplicate image number across aspect buckets: {entry['id']}")
            seen.add(entry["id"])
            entries.append({**entry, "image": str(Path(path.name) / entry["image"]),
                            "caption": str(Path(path.name) / entry["caption"])})

    digest = hashlib.sha256(b"sdxl-trainer-bucket-revision-v1\0")
    digest.update(json.dumps(identities, separators=(",", ":")).encode("ascii"))
    return {"schema_version": _SCHEMA, "kind": "sdxl-trainer-dataset", "finalized": True,
            **caption_metadata, "tokenizers": tokenizers, "entries": entries}, digest.hexdigest()
