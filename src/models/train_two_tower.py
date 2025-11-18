from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import TwoTowerTrainingConfig, load_training_config
from .two_tower.pipeline import run_pipeline


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Two-Tower recall model")
    parser.add_argument(
        "--config",
        type=str,
        default="config/training.yaml",
        help="Path to training YAML config",
    )
    parser.add_argument(
        "--metrics-out",
        type=str,
        default="artifacts/two_tower/training_metrics.json",
        help="Optional path to dump training metrics as JSON",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config = load_training_config(args.config)
    metrics = run_pipeline(config)

    metrics_path = Path(args.metrics_out)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)


if __name__ == "__main__":
    main()

