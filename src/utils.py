"""Small helpers shared by all stages: paths, random generators, saving results."""
import hashlib
import json
import platform
import sys
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent  # the project folder


def resolve(path):
    """Paths in config.yaml are relative to the project folder, wherever you run from."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def stage_rng(seed, stage_name):
    """Give each stage its own random generator, derived from the base seed and the stage name.

    Changing the randomness in one stage then never shifts the random numbers
    another stage sees. crc32 is used because Python's built-in hash() changes
    between runs.
    """
    return np.random.default_rng([seed, zlib.crc32(stage_name.encode())])


@dataclass
class Context:
    """Everything a stage needs, passed as one object."""
    cfg: dict
    kit: object
    out_dir: Path
    results: dict = field(default_factory=dict)   # results of the stages that already ran

    def rng(self, stage_name):
        return stage_rng(self.cfg["seed"], stage_name)


def _to_builtin(obj):
    """Let json.dump handle numpy numbers and arrays."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Cannot save {type(obj)} to JSON")


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_to_builtin)


def run_info(cfg, argv):
    """Record what produced the outputs: command, settings fingerprint, library versions."""
    versions = {}
    for pkg in ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "pyyaml", "pillow"]:
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            versions[pkg] = "not installed"
    cfg_text = yaml.safe_dump(cfg, sort_keys=True)
    return {
        "command": " ".join(argv),
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_sha256": hashlib.sha256(cfg_text.encode()).hexdigest()[:12],
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": versions,
    }
