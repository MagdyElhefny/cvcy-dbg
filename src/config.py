"""Load config.yaml and apply command-line overrides such as --set evaluation.enroll_images=3."""
import yaml


def load_config(path, overrides=()):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for item in overrides:
        apply_override(cfg, item)
    return cfg


def apply_override(cfg, item):
    """Apply one 'dotted.key=value' override.

    The key must already exist in the config, so a typo fails loudly
    instead of being silently ignored (important when changing things live).
    """
    if "=" not in item:
        raise ValueError(f"Override must look like key=value, got: {item!r}")
    key, raw = item.split("=", 1)
    parts = key.strip().split(".")
    node = cfg
    for part in parts[:-1]:
        if not isinstance(node, dict) or part not in node:
            raise KeyError(f"Unknown setting: {key}")
        node = node[part]
    if not isinstance(node, dict) or parts[-1] not in node:
        raise KeyError(f"Unknown setting: {key}")
    # yaml turns "3" into 3, "0.5" into 0.5, "true" into True, "[10, 50]" into a list
    node[parts[-1]] = yaml.safe_load(raw)
