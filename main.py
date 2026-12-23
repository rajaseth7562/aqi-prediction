from __future__ import annotations

import argparse

from src.eda_report import generate_analysis_report
from src.predict import predict_from_args
from src.train_model import run_training


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AQI Prediction System")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("train", help="Train the AQI prediction model")
    subparsers.add_parser("analyze", help="Generate charts and project summary report")

    predict_parser = subparsers.add_parser("predict", help="Predict AQI from input values")
    predict_parser.add_argument("--pm25", type=float, required=True)
    predict_parser.add_argument("--pm10", type=float, required=True)
    predict_parser.add_argument("--no2", type=float, required=True)
    predict_parser.add_argument("--so2", type=float, required=True)
    predict_parser.add_argument("--co", type=float, required=True)
    predict_parser.add_argument("--o3", type=float, required=True)
    predict_parser.add_argument("--temperature", type=float, required=True)
    predict_parser.add_argument("--humidity", type=float, required=True)
    predict_parser.add_argument("--wind_speed", type=float, required=True)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "train":
        run_training()
    elif args.command == "analyze":
        generate_analysis_report()
    elif args.command == "predict":
        predict_from_args(args)


if __name__ == "__main__":
    main()
