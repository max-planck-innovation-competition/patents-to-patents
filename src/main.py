"""Command-line entry point for the patent citation benchmark."""

import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("test-ranking", "test-bm25"))
    parser.add_argument("--test-dataset-path", required=True)
    parser.add_argument("--test-data-type", required=True)
    parser.add_argument("--test-model-path")
    parser.add_argument("--pooling", choices=("cls", "mean"), default="cls")
    args = parser.parse_args()

    dataset_path = Path(args.test_dataset_path)
    if dataset_path.suffix.lower() == ".pkl":
        parser.error("Benchmarking requires sampled JSONL; run make sample-data on the candidate .pkl first")
    if not dataset_path.is_file():
        parser.error(f"Missing benchmark JSONL: {dataset_path}; run make sample-data first")

    if args.mode == "test-bm25":
        from src.models.test_bm25 import test as test_bm25

        test_bm25(args.test_dataset_path, args.test_data_type)
        return

    if not args.test_model_path:
        parser.error("--test-model-path is required for test-ranking")

    from src.models_config import (
        get_model_adapter, get_model_doc_text, get_model_normalize, get_model_q_text,
    )
    from src.models.test_model import test_model_with_ranking

    # Kept from cross-corpus_testing: model-specific prefixes and normalization.
    model_name = Path(args.test_model_path).name
    test_model_with_ranking(
        args.test_model_path,
        args.test_dataset_path,
        args.test_data_type,
        args.pooling,
        q_text=get_model_q_text(model_name),
        doc_text=get_model_doc_text(model_name),
        normalize=get_model_normalize(model_name),
        adapter=get_model_adapter(model_name),
    )


if __name__ == "__main__":
    main()
