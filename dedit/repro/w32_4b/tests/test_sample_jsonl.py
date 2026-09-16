#!/usr/bin/env python3
import hashlib
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    sampler = root / "scripts/sample_jsonl.py"
    with tempfile.TemporaryDirectory() as directory:
        temporary = Path(directory)
        source = temporary / "source.jsonl"
        output = temporary / "sample.jsonl"
        manifest = temporary / "sample_manifest.json"
        rows = [
            json.dumps({"conversations": [{"value": str(index)}]}) + "\n"
            for index in range(10)
        ]
        source.write_text("".join(rows), encoding="utf-8")
        command = [
            sys.executable,
            str(sampler),
            "--input",
            str(source),
            "--output",
            str(output),
            "--manifest",
            str(manifest),
            "--expected-input-rows",
            "10",
            "--expected-input-sha256",
            sha256(source),
            "--sample-size",
            "4",
            "--seed",
            "42",
        ]
        subprocess.run(command, check=True, capture_output=True, text=True)

        chosen = sorted(random.Random(42).sample(range(10), 4))
        assert output.read_text(encoding="utf-8") == "".join(rows[i] for i in chosen)
        metadata = json.loads(manifest.read_text(encoding="utf-8"))
        assert metadata["output_rows"] == 4
        assert metadata["seed"] == 42
        assert metadata["order"] == "original_input_order"

        subprocess.run(
            [*command, "--verify-only"],
            check=True,
            capture_output=True,
            text=True,
        )

    print("verified: deterministic JSONL sampling and manifest replay")


if __name__ == "__main__":
    main()
