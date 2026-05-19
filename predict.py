#!/usr/bin/env python3
"""
Unified Prediction Entry Point

Delegates ALL logic to prediction_service.predict_from_run().
This script only handles command-line argument parsing.

Usage:
    python predict.py --model model.pkl --input '[[170, 70, 30, 0], [180, 85, 55, 1]]'
    python predict.py --model random_forest.joblib --input-data new_samples.csv
    python predict.py --list-models
"""

import argparse
import json
import os
import sys

from prediction_service import predict_from_run, list_models


def main():
    parser = argparse.ArgumentParser(
        description="Unified prediction service for scikit-learn models"
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List all available models and exit",
    )
    parser.add_argument(
        "--model",
        type=str,
        help="Path to the model file (.pkl or .joblib)",
    )
    parser.add_argument(
        "--input",
        type=str,
        help="Input features as JSON array (e.g., '[[1,2,3], [4,5,6]]')",
    )
    parser.add_argument(
        "--input-data",
        type=str,
        help="Path to CSV file containing input features",
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=["json", "csv", "text"],
        default="json",
        help="Output format (default: json)",
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default=os.getcwd(),
        help="Directory containing model files",
    )

    args = parser.parse_args()

    if args.list_models:
        models = list_models()
        print(json.dumps(models, indent=2))
        return

    if not args.model:
        parser.error("--model is required unless --list-models is specified")

    if not args.input and not args.input_data:
        parser.error("Either --input or --input-data must be provided")

    if args.input and args.input_data:
        parser.error("Cannot specify both --input and --input-data")

    try:
        input_data = json.loads(args.input) if args.input else args.input_data
        output_format_map = {"json": "json", "csv": "dataframe", "text": "text"}
        output_format = output_format_map[args.format]

        result = predict_from_run(
            model_path=args.model,
            input_data=input_data,
            output_format=output_format,
        )

        if args.format == "csv":
            print(result.to_csv(index=False))
        elif args.format == "json":
            print(json.dumps(result, indent=2))
        else:
            print(result)

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
