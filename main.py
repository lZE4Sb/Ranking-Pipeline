"""Entry point: load config, validate types, seed RNGs, print a summary."""

import sys

from omegaconf import OmegaConf

from src.env import seed_everything


def load_config() -> OmegaConf:
    """Load ``config.yaml`` with OmegaConf (shared with tests)."""
    return OmegaConf.load("config.yaml")


def main() -> None:
    """Read config, check parameter types, seed and print an environment summary."""
    cfg = load_config()
    seed = cfg.general.seed
    debug = cfg.general.debug

    if not isinstance(seed, int):
        raise TypeError(f"general.seed must be an int, got {type(seed).__name__}")
    if not isinstance(debug, bool):
        raise TypeError(f"general.debug must be a bool, got {type(debug).__name__}")

    seed_everything(seed)

    print(f"Python version: {sys.version}")
    print(f"seed={seed}")
    print(f"debug={debug}")


if __name__ == "__main__":
    main()
