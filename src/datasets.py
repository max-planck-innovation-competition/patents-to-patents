"""Read sampled benchmark JSONL produced by the local preparation script."""
import json


def read_jsonl(dataset_path):
    """Yield benchmark records, including Unicode patent text and blank-line handling."""
    with open(dataset_path, encoding="utf-8") as data_file:
        for line_number, line in enumerate(data_file, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number} of {dataset_path}") from error
