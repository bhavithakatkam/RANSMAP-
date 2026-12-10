"""Model version registry and safe active-model activation/rollback."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from backend.config import (
    ACTIVE_MODEL_DIR,
    ACTIVE_MODEL_POINTER,
    MODEL_VERSIONS_DIR,
    SAVED_MODELS_DIR,
)
from backend.database import (
    count_model_versions,
    get_active_model_version,
    get_model_version,
    insert_model_version,
    list_model_versions,
    set_active_model_version,
    update_model_version,
)

logger = logging.getLogger(__name__)


class ModelRegistryError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def model_dir_for(version: Dict[str, Any]) -> Path:
    raw = Path(version["model_dir"])
    return raw if raw.is_absolute() else (SAVED_MODELS_DIR / raw)


def resolve_active_model() -> Tuple[Path, Optional[Dict[str, Any]]]:
    """Returns the active model directory and its registry metadata."""
    try:
        active = get_active_model_version()
    except Exception as exc:  # database may not be initialized yet
        logger.warning("Could not read active model from registry: %s", exc)
        active = None
    if active:
        directory = model_dir_for(active)
        if _is_valid_model_dir(directory):
            return directory, active
        logger.warning("Active model version %s is missing artifacts at %s", active["id"], directory)

    if _is_valid_model_dir(ACTIVE_MODEL_DIR):
        return ACTIVE_MODEL_DIR, None
    raise ModelRegistryError(
        "No usable model artifacts were found. Run research/train.py or restore saved_models/."
    )


def _is_valid_model_dir(directory: Path) -> bool:
    return (directory / "meta.json").is_file() and (directory / "model.weights.h5").is_file()


def _read_meta(directory: Path) -> Dict[str, Any]:
    try:
        return json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write_pointer(version: Dict[str, Any]) -> None:
    ACTIVE_MODEL_POINTER.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "active_version_id": version["id"],
        "version_label": version["version_label"],
        "model_dir": version["model_dir"],
        "updated_at": _now(),
    }
    temporary = ACTIVE_MODEL_POINTER.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(ACTIVE_MODEL_POINTER)


def _read_pointer() -> Optional[Dict[str, Any]]:
    if not ACTIVE_MODEL_POINTER.is_file():
        return None
    try:
        return json.loads(ACTIVE_MODEL_POINTER.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def ensure_registry() -> Optional[Dict[str, Any]]:
    """Register the shipped baseline as v1 and repair the active pointer."""
    try:
        total = count_model_versions()
    except Exception as exc:
        logger.warning("Model registry unavailable: %s", exc)
        return None

    if total == 0:
        if not _is_valid_model_dir(ACTIVE_MODEL_DIR):
            logger.warning("Baseline model artifacts are missing; registry not seeded.")
            return None
        meta = _read_meta(ACTIVE_MODEL_DIR)
        try:
            relative = ACTIVE_MODEL_DIR.relative_to(SAVED_MODELS_DIR).as_posix()
        except ValueError:
            relative = str(ACTIVE_MODEL_DIR)
        version = insert_model_version(
            version_label="v1-baseline",
            model_dir=relative,
            status="active",
            mode=meta.get("mode", "binary"),
            metrics={
                "mean_micro_f1": meta.get("mean_micro_f1"),
                "best_micro_f1": meta.get("best_micro_f1"),
                "f1_runs": meta.get("micro_f1_runs") or meta.get("micro_f_runs"),
            },
            meta={"names": meta.get("names", []), "features": meta.get("features", "all")},
            checksum=sha256_file(ACTIVE_MODEL_DIR / "model.weights.h5"),
            created_by_name="system",
            notes="Shipped baseline registered automatically.",
        )
        _write_pointer(version)
        logger.info("Registered baseline model as %s", version["version_label"])
        return version

    active = get_active_model_version()
    pointer = _read_pointer()
    if not active and pointer:
        candidate = get_model_version(int(pointer.get("active_version_id", 0)))
        if candidate and _is_valid_model_dir(model_dir_for(candidate)):
            active = set_active_model_version(candidate["id"])
    if not active:
        versions = [v for v in list_model_versions() if _is_valid_model_dir(model_dir_for(v))]
        if versions:
            active = set_active_model_version(versions[0]["id"])
    if active:
        if not pointer or pointer.get("active_version_id") != active["id"]:
            _write_pointer(active)
    return active


def create_version_directory(label: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", label).strip("-") or "candidate"
    MODEL_VERSIONS_DIR.mkdir(parents=True, exist_ok=True)
    candidate = MODEL_VERSIONS_DIR / safe
    suffix = 2
    while candidate.exists():
        candidate = MODEL_VERSIONS_DIR / f"{safe}-{suffix}"
        suffix += 1
    candidate.mkdir(parents=True)
    return candidate


def register_model_directory(
    directory: Path,
    version_label: str,
    *,
    status: str = "staged",
    metrics: Optional[Dict[str, Any]] = None,
    created_by: Optional[int] = None,
    created_by_name: str = "",
    notes: str = "",
    parent_version_id: Optional[int] = None,
    training_job_id: Optional[int] = None,
) -> Dict[str, Any]:
    if not _is_valid_model_dir(directory):
        raise ModelRegistryError("Candidate model directory is missing meta.json or model.weights.h5")
    try:
        relative = directory.relative_to(SAVED_MODELS_DIR).as_posix()
    except ValueError:
        relative = str(directory)
    meta = _read_meta(directory)
    version = insert_model_version(
        version_label=version_label,
        model_dir=relative,
        status=status,
        mode=meta.get("mode", "binary"),
        metrics=metrics or {},
        meta={"names": meta.get("names", []), "features": meta.get("features", "all")},
        checksum=sha256_file(directory / "model.weights.h5"),
        created_by=created_by,
        created_by_name=created_by_name,
        notes=notes,
        parent_version_id=parent_version_id,
        training_job_id=training_job_id,
    )
    meta["version_id"] = version["id"]
    meta["version_label"] = version_label
    meta["registered_at"] = _now()
    (directory / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return version


def list_versions_for_api() -> list[Dict[str, Any]]:
    versions = list_model_versions()
    for version in versions:
        directory = model_dir_for(version)
        version["available"] = _is_valid_model_dir(directory)
        version["size_bytes"] = (
            (directory / "model.weights.h5").stat().st_size
            if (directory / "model.weights.h5").is_file()
            else 0
        )
    return versions


def activate_version(
    version_id: int,
    *,
    actor: Optional[Dict[str, Any]] = None,
    notes: str = "",
) -> Dict[str, Any]:
    version = get_model_version(version_id)
    if not version:
        raise ModelRegistryError("Model version not found")
    directory = model_dir_for(version)
    if not _is_valid_model_dir(directory):
        raise ModelRegistryError("Model artifacts are missing or corrupt")

    # Load the new model before committing the activation. The predictor swap only
    # happens after a successful load, so the previous active model stays usable
    # if the candidate is invalid.
    from backend.predictor import reload_predictor

    reload_predictor(directory, version=version)

    activated = set_active_model_version(version_id)
    if not activated:
        raise ModelRegistryError("Could not mark model version active")
    _write_pointer(activated)
    if notes:
        update_model_version(version_id, notes=(version.get("notes") or "") + f"\n{_now()}: {notes}".strip())
    return activated


def previous_version(version_id: int) -> Optional[Dict[str, Any]]:
    versions = [
        version
        for version in list_model_versions()
        if version["id"] < version_id
        and version["status"] != "failed"
        and _is_valid_model_dir(model_dir_for(version))
    ]
    return versions[0] if versions else None


def rollback_version(
    *,
    actor: Optional[Dict[str, Any]] = None,
    notes: str = "Rollback requested",
) -> Dict[str, Any]:
    active = get_active_model_version()
    if not active:
        raise ModelRegistryError("There is no active model to roll back from")
    target = previous_version(active["id"])
    if not target:
        raise ModelRegistryError("No earlier valid model version is available for rollback")
    return activate_version(target["id"], actor=actor, notes=notes)


def copy_model_to_version(source: Path, label: str) -> Path:
    destination = create_version_directory(label)
    for name in ("meta.json", "model.weights.h5"):
        source_file = source / name
        if not source_file.is_file():
            raise ModelRegistryError(f"Source model is missing {name}")
        shutil.copy2(source_file, destination / name)
    return destination
