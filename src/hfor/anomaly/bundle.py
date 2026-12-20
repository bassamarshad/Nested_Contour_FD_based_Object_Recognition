"""SHA-256 checksum computation and fail-closed verification for pipeline bundles."""

from __future__ import annotations

import hashlib
from collections.abc import Collection
from pathlib import Path

from hfor.anomaly.types import Pass2PipelineManifest

_HASH_CHUNK_BYTES = 65536


class BundleIntegrityError(ValueError):
    """Raised when a persisted ``Pass2AnomalyPipeline`` bundle fails integrity checks."""


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_bundle_checksums(
    model_dir: Path,
    *,
    exclude: Collection[str] = ("pipeline_manifest.json",),
) -> dict[str, str]:
    """Compute sorted POSIX-relative SHA-256 checksums for all files inside ``model_dir``."""
    if not model_dir.is_dir():
        msg = f"Pipeline bundle directory does not exist: {model_dir}"
        raise FileNotFoundError(msg)

    excluded = set(exclude)
    checksums: dict[str, str] = {}
    for item in sorted(model_dir.rglob("*")):
        if not item.is_file():
            continue
        rel_posix = item.relative_to(model_dir).as_posix()
        if rel_posix in excluded:
            continue
        checksums[rel_posix] = _sha256_file(item)
    return checksums


def derive_bundle_id(checksums: dict[str, str]) -> str:
    """Derive a deterministic short content-addressed bundle identifier."""
    hasher = hashlib.sha256()
    for rel_path, digest in sorted(checksums.items()):
        hasher.update(rel_path.encode("utf-8"))
        hasher.update(b":")
        hasher.update(digest.encode("ascii"))
        hasher.update(b"\n")
    return f"hfor-bundle-{hasher.hexdigest()[:12]}"


def verify_pipeline_bundle(
    model_dir: Path,
    *,
    require_checksums: bool = False,
) -> tuple[bool, dict[str, str]]:
    """Verify SHA-256 checksums recorded in ``model_dir/pipeline_manifest.json``.

    Returns ``(verified, checksums)`` where ``verified`` is ``False`` only for legacy
    manifests without recorded ``file_checksums`` when ``require_checksums=False``.
    Raises ``BundleIntegrityError`` on any missing file, path traversal, or digest mismatch.
    """
    manifest_path = model_dir / "pipeline_manifest.json"
    if not manifest_path.is_file():
        msg = f"Pipeline manifest not found: {manifest_path}"
        raise BundleIntegrityError(msg)

    try:
        manifest = Pass2PipelineManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
    except Exception as exc:
        msg = f"Invalid pipeline manifest at {manifest_path}: {exc}"
        raise BundleIntegrityError(msg) from exc

    if not manifest.file_checksums:
        if require_checksums:
            msg = f"Pipeline manifest at {manifest_path} does not contain file_checksums."
            raise BundleIntegrityError(msg)
        return False, {}

    root_resolved = model_dir.resolve()
    for rel_path, expected_digest in sorted(manifest.file_checksums.items()):
        rel = Path(rel_path)
        if rel.is_absolute():
            msg = f"Absolute path forbidden in bundle checksum manifest: {rel_path!r}"
            raise BundleIntegrityError(msg)
        target = (model_dir / rel).resolve()
        try:
            target.relative_to(root_resolved)
        except ValueError as exc:
            msg = f"Checksum manifest path escapes bundle directory: {rel_path!r}"
            raise BundleIntegrityError(msg) from exc
        if not target.is_file():
            msg = f"Bundle artifact missing: {rel_path!r} (expected under {model_dir})"
            raise BundleIntegrityError(msg)
        actual_digest = _sha256_file(target)
        if actual_digest != expected_digest:
            msg = (
                f"SHA-256 checksum mismatch for {rel_path!r}: "
                f"expected {expected_digest}, got {actual_digest}."
            )
            raise BundleIntegrityError(msg)

    return True, dict(manifest.file_checksums)
