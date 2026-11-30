from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import yaml


def parse_args_with_config(
    parser: argparse.ArgumentParser,
    argv: Sequence[str] | None = None,
) -> argparse.Namespace:
    """Parse CLI arguments after applying optional YAML defaults."""
    if not any(action.dest == "config" for action in parser._actions):
        parser.add_argument(
            "--config",
            type=Path,
            help="Optional YAML file with command-line defaults.",
        )
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=Path)
    known, _ = pre_parser.parse_known_args(argv)
    if known.config:
        config_path = known.config.expanduser().resolve()
        if not config_path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        with config_path.open("r", encoding="utf-8") as handle:
            payload = yaml.safe_load(handle) or {}
        if not isinstance(payload, dict):
            raise ValueError("The YAML configuration must contain a mapping")
        parser.set_defaults(**payload)
    return parser.parse_args(argv)
