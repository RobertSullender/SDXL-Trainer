"""Saved crop-review decisions and idempotent partial imports for one project."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re
import uuid

from .dataset import (
    ApprovedCrop, BUCKETS, CropSource, _background_color, _validate_crop_box, crop_requires_upscaling,
)
from .paths import atomic_json


FILENAME = "crop-review.json"
STATUSES = frozenset({"Pending", "Approved", "Skipped", "Imported"})


def source_to_dict(source: CropSource) -> dict:
    return {"path": str(source.path), "width": source.width, "height": source.height,
            "identity": list(source.identity)}


def source_from_dict(value: dict) -> CropSource:
    if not isinstance(value, dict):
        raise ValueError("Invalid saved crop source.")
    path = value.get("path")
    width, height, identity = value.get("width"), value.get("height"), value.get("identity")
    if (not isinstance(path, str) or "\0" in path or not Path(path).is_absolute()
            or type(width) is not int or type(height) is not int or width <= 0 or height <= 0
            or not isinstance(identity, list) or len(identity) != 5 or any(type(item) is not int for item in identity)):
        raise ValueError("Invalid saved crop source path, dimensions or file identity.")
    return CropSource(Path(path), width, height, tuple(identity))


def crop_from_row(row: dict) -> ApprovedCrop:
    return ApprovedCrop(source_from_dict(row["source"]), tuple(row["box"]),
                        tuple(row["bucket"]) if row["bucket"] is not None else None)


def _path(project) -> Path:
    path = Path(project.root) / FILENAME
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("Crop progress must be a regular file inside the project.")
    return path


def _validate(project, state: dict) -> None:
    if (not isinstance(state, dict) or state.get("schema_version") != 1
            or not isinstance(state.get("session_id"), str)
            or not re.fullmatch(r"[0-9a-f]{32}", state["session_id"])
            or not isinstance(state.get("fit"), str) or state["fit"] not in {"crop", "pad"}
            or type(state.get("allow_upscale")) is not bool
            or type(state.get("backdrop")) is not int or not 0 <= state["backdrop"] <= 255
            or not isinstance(state.get("rows"), list) or len(state["rows"]) > 200000):
        raise ValueError("Invalid saved crop review settings.")
    if not isinstance(state.get("background"), str):
        raise ValueError("Invalid saved crop background.")
    _background_color(state["background"])
    ids, paths = set(), set()
    for row in state["rows"]:
        if (not isinstance(row, dict) or not isinstance(row.get("id"), str)
                or not re.fullmatch(r"[0-9a-f]{32}", row["id"]) or row["id"] in ids
                or not isinstance(row.get("status"), str) or row["status"] not in STATUSES):
            raise ValueError("Invalid or duplicate saved crop image.")
        ids.add(row["id"])
        source = source_from_dict(row.get("source"))
        source_path = source.path.resolve()
        if source_path == project.root or project.root in source_path.parents or source_path in paths:
            raise ValueError("Saved crop sources must be distinct originals outside the project.")
        paths.add(source_path)
        box = row.get("box")
        if not isinstance(box, list):
            raise ValueError("Invalid saved crop coordinates.")
        _validate_crop_box(source.size, tuple(box))
        bucket = row.get("bucket")
        if bucket is not None and (not isinstance(bucket, list) or tuple(bucket) not in BUCKETS
                                   or any(type(item) is not int for item in bucket)):
            raise ValueError("Invalid saved SDXL bucket.")
    if state.get("current") is not None and state["current"] not in ids:
        raise ValueError("Invalid saved crop selection.")


def has_remaining(state: dict) -> bool:
    return any(row["status"] in {"Pending", "Approved"} for row in state["rows"])


def _reconcile(project, state: dict) -> dict:
    state = deepcopy(state)
    committed = {entry.crop_review_id for entry in project.entries if entry.crop_review_id}
    for row in state["rows"]:
        if row["id"] in committed:
            row["status"] = "Imported"
    return state


def session_exists(project) -> bool:
    return _path(project).exists()


def load_session(project) -> dict | None:
    path = _path(project)
    if not path.exists():
        return None
    if path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("Saved crop progress is too large to read safely.")
    state = json.loads(path.read_text(encoding="utf-8"))
    _validate(project, state)
    return _reconcile(project, state)


def save_session(project, state: dict) -> None:
    path = _path(project)
    _validate(project, state)
    atomic_json(path, _reconcile(project, state))


def create_session(project, sources, fit: str, background: str, allow_upscale: bool) -> dict:
    previous = load_session(project)
    if previous is not None and has_remaining(previous):
        raise ValueError("Resume the project's saved crop review before starting another reviewed import.")
    rows = [{"id": uuid.uuid4().hex, "source": source_to_dict(source),
             "box": [0, 0, *source.size], "bucket": None, "status": "Pending"} for source in sources]
    state = {"schema_version": 1, "session_id": uuid.uuid4().hex,
             "fit": fit, "background": background, "allow_upscale": allow_upscale,
             "backdrop": 10, "current": rows[0]["id"] if rows else None, "rows": rows}
    save_session(project, state)
    return state


def import_approved(project, state: dict, selected_ids=None, *, get_caption_counter=None):
    """Commit approved rows, then progress. Project markers repair an interrupted save."""
    _validate(project, state)
    saved = load_session(project)
    if saved is None or saved["session_id"] != state["session_id"]:
        raise ValueError("This crop review is no longer the project's active session.")
    state = _reconcile(project, state)
    selected = None if selected_ids is None else set(selected_ids)
    known = {row["id"] for row in state["rows"]}
    if selected is not None and not selected <= known:
        raise ValueError("Unknown images selected for partial crop import.")
    rows = [row for row in state["rows"] if row["status"] == "Approved"
            and (selected is None or row["id"] in selected)]
    if not rows:
        save_session(project, state)
        return [], state
    crops = [crop_from_row(row) for row in rows]
    if not state["allow_upscale"]:
        for crop in crops:
            size = (crop.box[2] - crop.box[0], crop.box[3] - crop.box[1])
            if crop_requires_upscaling(size, state["fit"], crop.bucket):
                raise ValueError(f"Approved crop requires upscaling: {crop.source.path.name}. Review it before importing.")
    review_ids = {crop.source.path.resolve(): row["id"] for crop, row in zip(crops, rows)}
    entries = project.import_approved_crops(crops, state["fit"], state["background"],
                                            allow_upscale=state["allow_upscale"], review_ids=review_ids,
                                            get_caption_counter=get_caption_counter)
    committed = {entry.crop_review_id for entry in entries}
    for row in state["rows"]:
        if row["id"] in committed:
            row["status"] = "Imported"
    save_session(project, state)
    return entries, state


def clear_completed_session(project) -> None:
    state = load_session(project)
    if state is not None and has_remaining(state):
        raise ValueError("The crop review still has pending or approved images.")
    _path(project).unlink(missing_ok=True)
