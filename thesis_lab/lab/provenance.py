"""
provenance.py -- "proof" that a result came from a specific code + data + env.

Writes a manifest with: timestamp, machine, Python + package versions,
SHA-256 of every raw data file and every source file, and the full config.
An examiner can re-run the scripts and compare hashes to confirm nothing changed.
"""
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import version

from . import config

PACKAGES = ["numpy", "pandas", "scikit-learn", "xgboost", "scipy",
            "scikit-posthocs", "matplotlib"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _config_snapshot():
    return {k: (str(v) if not isinstance(v, (int, float, str, list, dict, tuple)) else v)
            for k, v in vars(config).items() if k.isupper()}


def build_manifest(data_files):
    src_files = sorted((config.LAB_DIR / "lab").glob("*.py")) + \
        sorted((config.LAB_DIR / "scripts").glob("*.py"))
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": {p: version(p) for p in PACKAGES},
        "data_sha256": {str(f.relative_to(config.PROJECT_DIR)): sha256(f)
                        for f in sorted(set(data_files))},
        "code_sha256": {str(f.relative_to(config.LAB_DIR)): sha256(f) for f in src_files},
        "config": _config_snapshot(),
    }


def write_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
