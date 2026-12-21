"""Entry point: load config, validate it, seed RNGs, print a summary."""

import sys
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from src.env import seed_everything


def _validate_general(root: DictConfig) -> None:
    if "general" not in root:
        raise ValueError("missing required section 'general'")
    general = root["general"]
    if not isinstance(general, DictConfig):
        raise TypeError(f"general must be a mapping, got {type(general).__name__}")

    if "seed" not in general:
        raise ValueError("missing required field 'general.seed'")
    seed = general["seed"]
    if type(seed) is not int:
        raise TypeError(f"general.seed must be an int, got {type(seed).__name__}")
    if not 0 <= seed < 2**32:
        raise ValueError(f"general.seed must be in [0, 2**32), got {seed}")

    if "debug" not in general:
        raise ValueError("missing required field 'general.debug'")
    debug = general["debug"]
    if type(debug) is not bool:
        raise TypeError(f"general.debug must be a bool, got {type(debug).__name__}")


def load_config(path: str | Path = "config.yaml") -> DictConfig:
    """Load and validate a YAML config (shared with tests)."""
    cfg = OmegaConf.load(path)
    if not isinstance(cfg, DictConfig):
        raise TypeError(f"config root must be a mapping, got {type(cfg).__name__}")
    _validate_general(cfg)
    return cfg


def main() -> None:
    """Read config, validate it, seed and print an environment summary."""
    cfg = load_config()
    seed = cfg.general.seed
    debug = cfg.general.debug

    seed_everything(seed)

    print(f"Python version: {sys.version}")
    print(f"seed={seed}")
    print(f"debug={debug}")


if __name__ == "__main__":
    main()
