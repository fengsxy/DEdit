"""The 7-suite dataset table, as an ADDITIVE overlay on the pinned harness.

Suites 1-5 (gsm8k, math500, humaneval, mbpp, mt-bench) come from the pinned
`dflash.benchmark.DATASETS` untouched, so their prompt text is byte-identical to
the official protocol.

Suites 6-7 (aime25, livecodebench) do not exist in the official harness. We take
their loaders and prompt formats VERBATIM from Domino's `model/utils.py` --
Domino is the party that introduced them, so using its wording is the choice
that cannot be accused of favouring us. Two deviations are forced and recorded:

  aime25       Domino loads MathArena/aime_2025. Only yentinglin/aime_2025 is in
               the offline cache. Both are the same 30 AIME-2025 problems and
               both expose a `problem` column, so the prompt text is identical;
               only the hub path differs.
  livecodebench
               Domino loads code_generation_lite via raw jsonl URLs (no network
               here). The cache has code_generation, whose `question_content` and
               `starter_code` columns are the only fields the formatter reads, so
               the rendered prompt is identical for shared problems. The problem
               SET differs (400 here), so this suite is comparable ACROSS OUR SIX
               MODELS but not against numbers printed by Domino's paper.

Everything about how these are consumed -- chat template, max_new_tokens,
temperature, the timing path -- stays with the pinned harness.
"""
from __future__ import annotations

# Domino model/utils.py:274-277
AIME25_PROMPT = (
    "{problem}\nPlease reason step by step, and "
    "put your final answer within \\boxed{{}}."
)

# Domino model/utils.py:314-328, transcribed exactly.
LCB_SYSTEM_PROMPT = (
    "You are an expert Python programmer. You will be given a question "
    "(problem specification) and will generate a correct Python program that "
    "matches the specification and passes all tests. You will NOT return "
    "anything except for the program"
)


def format_livecodebench(doc) -> str:
    question_block = f"### Question:\n{doc['question_content']}"
    if doc.get("starter_code"):
        format_message = "### Format: Use the following code structure:"
        code_block = f"```python\n{doc['starter_code']}\n```"
    else:
        format_message = "### Format: Write your code in the following format:"
        code_block = "```python\n# YOUR CODE HERE\n```"
    answer_footer = "### Answer: (use the provided format with backticks)"
    return (
        f"{LCB_SYSTEM_PROMPT}\n\n{question_block}\n\n"
        f"{format_message}\n{code_block}\n\n{answer_footer}"
    )


EXTRA_DATASETS = {
    "aime25": {
        "load_args": ("yentinglin/aime_2025",),
        "load_kwargs": {"split": "train"},
        "format": lambda x: AIME25_PROMPT.format(**x),
        "expected_records": 30,
        "provenance": "Domino model/utils.py:274 (MathArena/aime_2025 -> "
                      "yentinglin/aime_2025, same 30 problems, offline cache)",
    },
    "livecodebench": {
        "load_args": ("livecodebench/code_generation",),
        "load_kwargs": {"split": "test"},
        "format": format_livecodebench,
        "expected_records": 400,
        "provenance": "Domino model/utils.py:309 (code_generation_lite -> "
                      "code_generation, same formatter fields, offline cache)",
    },
}

SUITES = ["gsm8k", "math500", "humaneval", "mbpp", "mt-bench",
          "aime25", "livecodebench"]

# Record counts we require before trusting a run. The first five are the pinned
# harness's own EXPECTED_RECORD_COUNTS; a mismatch means the cache drifted.
EXPECTED_RECORDS = {
    "gsm8k": 1319, "math500": 500, "humaneval": 164, "mbpp": 257,
    "mt-bench": 80, "aime25": 30, "livecodebench": 400,
}


def load_suite(benchmark, name: str) -> list[dict]:
    """Load one suite as [{"turns": [...]}, ...].

    The five official suites go through `benchmark.load_and_process_dataset`
    untouched, so their prompts are byte-identical to the official protocol. The
    two extras are read from the same cache directory in the same jsonl layout --
    `benchmark.DATASETS` is NOT monkeypatched, so nothing about the pinned
    harness's behaviour on the official suites can change.
    """
    import json

    if name in EXTRA_DATASETS:
        path = benchmark.CACHE_DIR / f"{name}.jsonl"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} missing -- run prepare_extra_cache first"
            )
        with path.open() as handle:
            return [json.loads(line) for line in handle]
    return benchmark.load_and_process_dataset(name)


def prepare_extra_cache(cache_dir) -> dict:
    """Materialise aime25/livecodebench into the pinned harness's cache layout.

    Writes {"turns": [...]} jsonl exactly like `benchmark._prepare_dataset`, so
    `benchmark.load_and_process_dataset` picks them up with no code change and
    the harness's own chat templating applies unmodified.
    """
    import json
    import os
    from datasets import load_dataset

    written = {}
    cache_dir.mkdir(parents=True, exist_ok=True)
    for name, cfg in EXTRA_DATASETS.items():
        out = cache_dir / f"{name}.jsonl"
        if out.exists():
            with out.open() as handle:
                written[name] = sum(1 for _ in handle)
            continue
        rows = load_dataset(*cfg["load_args"], **cfg["load_kwargs"])
        tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(
                    json.dumps({"turns": [cfg["format"](row)]},
                               ensure_ascii=False) + "\n"
                )
        os.replace(tmp, out)
        with out.open() as handle:
            written[name] = sum(1 for _ in handle)
        if written[name] != cfg["expected_records"]:
            raise RuntimeError(
                f"{name}: wrote {written[name]} records, "
                f"expected {cfg['expected_records']}"
            )
    return written
