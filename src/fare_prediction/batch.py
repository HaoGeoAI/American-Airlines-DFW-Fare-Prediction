import argparse
from pathlib import Path

import pandas as pd

from fare_prediction.config import settings
from fare_prediction.model import FareModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Run batch fare predictions.")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, default=settings.model_path)
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    frame["predicted_total_fare"] = FareModel(args.model).predict(frame)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
