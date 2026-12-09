"""Record what produced an embedding (package, model and library versions, settings, device)."""

from __future__ import annotations

import hashlib
import platform
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

from ._version import __version__

_LIBRARIES = (
    "numpy",
    "pandas",
    "scikit-learn",
    "scipy",
    "opencv-python-headless",
    "opencv-python",
    "Pillow",
    "torch",
    "torchvision",
    "transformers",
    "ultralytics",
)


def library_versions() -> dict[str, str | None]:
    """Installed versions of the libraries that influence results (``None`` if absent)."""
    versions: dict[str, str | None] = {}
    for lib in _LIBRARIES:
        try:
            versions[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            versions[lib] = None
    return versions


def collect(config: dict[str, Any], device: str | None, blocks: list[str]) -> dict[str, Any]:
    """Build a JSON-serialisable provenance record."""
    return {
        "simcitynet_version": __version__,
        "implementation_sha256": implementation_hash(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "device": device,
        "blocks": blocks,
        "config": config,
        "libraries": library_versions(),
        "paper": "Caliskan et al. (2025), SimCityNet, SSRN 5369073, doi:10.2139/ssrn.5369073",
    }


def implementation_hash() -> str:
    """Fingerprint Python sources, including uncommitted/local modifications."""
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def describe_backend(backend: Any, custom: bool) -> dict[str, Any]:
    """Identify the actual implementation, without claiming unverified custom weights."""
    record = {
        "implementation": f"{type(backend).__module__}.{type(backend).__qualname__}",
        "custom": custom,
    }
    for name in ("model_id", "weights", "revision", "resolved_revision", "device", "confidence"):
        value = getattr(backend, name, None)
        if isinstance(value, (str, int, float, bool)):
            record[name] = value
    return record
