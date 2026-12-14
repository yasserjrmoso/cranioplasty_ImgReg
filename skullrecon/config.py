"""Configuration loading."""

import copy
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(ROOT, "configs", "default.yaml")


def load_config(path=None):
    with open(path or DEFAULT_CONFIG) as fh:
        cfg = yaml.safe_load(fh)
    cfg["_root"] = ROOT
    return cfg


def abspath(cfg, rel):
    """Resolve a config path relative to the project root."""
    if rel is None:
        return None
    return rel if os.path.isabs(rel) else os.path.join(cfg.get("_root", ROOT), rel)


def case_dirs(cfg, case):
    """Output folders for one case (created on demand)."""
    root = cfg.get("_root", ROOT)
    dirs = {
        "processed": os.path.join(root, "data", "processed", case),
        "transforms": os.path.join(root, "data", "processed", case, "transforms"),
        "results": os.path.join(root, "results", case),
        "implant": os.path.join(root, "results", case, "implant"),
        "figures": os.path.join(root, "results", case, "figures"),
    }
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    return dirs


def merged(base, override):
    """Deep-merge two dicts (used by tests to tweak the default config)."""
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merged(out[k], v)
        else:
            out[k] = v
    return out
