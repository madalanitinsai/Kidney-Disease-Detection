from __future__ import annotations

import argparse
import json
from pathlib import Path

if __package__:
    from .model_runtime import evaluate_test_set, load_classifier
else:
    from model_runtime import evaluate_test_set, load_classifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TEST_ROOT = PROJECT_ROOT / "kidney_dataset_4000" / "test"
MODEL_PATH = PROJECT_ROOT / "kidney_classifier_model.h5"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the trained classifier on a labeled test directory."
    )
    parser.add_argument(
        "--test-dir",
        type=Path,
        default=DEFAULT_TEST_ROOT,
        help="Directory containing one subfolder per class (default: project test split).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path to save the JSON metrics and confusion matrix.",
    )
    args = parser.parse_args()

    model = load_classifier(MODEL_PATH)
    results = evaluate_test_set(model, args.test_dir)
    print(json.dumps(results, indent=2))
    print("\nConfusion matrix (rows = actual, columns = predicted):")
    print("Class order:", ", ".join(results["class_order"]))
    for row in results["confusion_matrix"]:
        print("  " + "  ".join(str(value) for value in row))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nMetrics saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
