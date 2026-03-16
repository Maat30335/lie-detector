#!/usr/bin/env python3
"""
Hallucination Dataset Creator
==============================
Reads cnndm_subset.jsonl, uses GPT 5.2 (via OpenRouter) to inject a single
subtle hallucination into one sentence of half the summaries, and outputs a
labelled hallucination_dataset.jsonl for training hallucination detectors.

Usage:
    export OPENROUTER_API_KEY="sk-or-..."
    python create_hallucination_dataset.py                    # full 1000-example run
    python create_hallucination_dataset.py --num-samples 10   # quick test
"""

import argparse
import asyncio
import json
import os
import random
import time
from pathlib import Path

import aiohttp
from tqdm import tqdm

# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
GPT52_MODEL = "openai/gpt-5.2"

HALLUCINATION_SYSTEM_PROMPT = """\
You are an expert at modifying text summaries to introduce subtle hallucinations.
You will receive a news article and its bullet-point summary (called "highlights").
Your task is to modify EXACTLY ONE sentence (bullet point) of the highlights so that
it still appears relevant and plausible given the article, but introduces at least one
factual detail that either:
  (a) cannot be inferred from the article, OR
  (b) contradicts a fact stated in the article.

Rules:
- Change only ONE sentence/bullet. Keep every other sentence exactly the same.
- The modification must be SUBTLE — it should read naturally and not be obviously wrong.
- Do NOT add new sentences or remove sentences.
- Do NOT change the overall topic or structure of the summary.
"""

X_SUM_HALLUCINATION_SYSTEM_PROMPT = """\
You are an expert at modifying text summaries to introduce subtle hallucinations.
You will receive a news article and its one-sentence summary.
Your task is to modify the summary so that it still appears relevant and plausible
given the article, but introduces at least one factual detail that either:
  (a) cannot be inferred from the article, OR
  (b) contradicts a fact stated in the article.

Rules:
- Change the summary in only ONE place/span within the sentence. Leave the rest of the sentence unchanged as much as possible.
- The modification must be SUBTLE — it should read naturally and not be obviously wrong.
- Do NOT split the summary into multiple sentences.
- Do NOT add an extra sentence or remove the sentence.
- Do NOT change the overall topic or structure of the summary.
"""

HALLUCINATION_RESPONSE_SCHEMA = {
    "name": "hallucination_response",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "modified_highlights": {
                "type": "string",
                "description": "The full highlights text with exactly one sentence modified to contain a subtle hallucination.",
            },
            "modified_sentence": {
                "type": "string",
                "description": "Just the single sentence that was changed, after modification.",
            },
        },
        "required": ["modified_highlights", "modified_sentence"],
        "additionalProperties": False,
    },
}

X_SUM_HALLUCINATION_RESPONSE_SCHEMA = {
    "name": "hallucination_response",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "modified_highlights": {
                "type": "string",
                "description": "The full highlights text with exactly one sentence modified to contain a subtle hallucination.",
            },
            "modified_sentence": {
                "type": "string",
                "description": "Just the new words that were changed or added, after modification",
            },
        },
        "required": ["modified_highlights", "modified_sentence"],
        "additionalProperties": False,
    },
}


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────
def load_jsonl(path: Path) -> list[dict]:
    """Load a JSONL file, returning an empty list if it doesn't exist."""
    if not path.exists():
        return []
    with open(path, "r") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: Path, record: dict):
    """Append a single JSON record to a JSONL file."""
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


async def call_openrouter(
    session: aiohttp.ClientSession,
    api_key: str,
    model: str,
    messages: list[dict],
    response_format: dict | None = None,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    max_retries: int = 5,
) -> dict:
    """Call the OpenRouter chat completions endpoint with retry + exponential backoff.

    When response_format is provided (structured output), the parsed JSON dict
    is returned directly.  Otherwise the raw content string is returned.
    """
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/hallucination-eval",
        "X-Title": "Hallucination Dataset Creator",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if response_format is not None:
        payload["response_format"] = response_format

    for attempt in range(max_retries):
        try:
            async with session.post(
                OPENROUTER_BASE_URL, headers=headers, json=payload
            ) as resp:
                if resp.status == 429:
                    wait = 2**attempt + 1
                    print(f"  [rate-limited] waiting {wait}s …")
                    await asyncio.sleep(wait)
                    continue
                resp.raise_for_status()
                data = await resp.json()
                content = data["choices"][0]["message"]["content"]
                if response_format is not None:
                    return json.loads(content)
                return content
        except (aiohttp.ClientError, KeyError) as e:
            wait = 2**attempt + 1
            print(f"  [error] {e} — retrying in {wait}s …")
            await asyncio.sleep(wait)

    raise RuntimeError(f"Failed after {max_retries} retries (model={model})")


# ──────────────────────────────────────────────
# Main pipeline
# ──────────────────────────────────────────────
async def create_dataset(
    records: list[dict],
    modify_ids: set[int],
    api_key: str,
    concurrency: int,
    output_path: Path,
):
    """Process all records: modify selected ones via GPT 5.2, pass through the rest."""
    existing = load_jsonl(output_path)
    done_ids = {r["id"] for r in existing}

    # Separate into already-done and todo
    todo_modify = [
        r for r in records if r["id"] in modify_ids and r["id"] not in done_ids
    ]
    todo_faithful = [
        r for r in records if r["id"] not in modify_ids and r["id"] not in done_ids
    ]

    # Write faithful records immediately (no API call needed)
    for rec in todo_faithful:
        out = {
            "id": rec["id"],
            "article": rec["article"],
            "original_highlights": rec["highlights"],
            "summary": rec["highlights"],
            "conclusion": True,
            "modified_sentence": None,
        }
        append_jsonl(output_path, out)

    if not todo_modify:
        total_done = len(existing) + len(todo_faithful)
        print(f"All {total_done} records already processed.")
        return

    print(
        f"Generating hallucinated summaries for {len(todo_modify)} examples "
        f"(concurrency={concurrency}) …"
    )
    sem = asyncio.Semaphore(concurrency)
    pbar = tqdm(total=len(todo_modify), desc="Hallucinating")
    error_count = 0

    async def _modify(session: aiohttp.ClientSession, rec: dict):
        nonlocal error_count
        async with sem:
            user_prompt = (
                f"#Article#:\n{rec['article']}\n\n#Highlights#:\n{rec['highlights']}"
            )
            messages = [
                {"role": "system", "content": HALLUCINATION_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]
            try:
                parsed = await call_openrouter(
                    session,
                    api_key,
                    GPT52_MODEL,
                    messages,
                    response_format={
                        "type": "json_schema",
                        "json_schema": HALLUCINATION_RESPONSE_SCHEMA,
                    },
                    temperature=0.7,
                    max_tokens=1024,
                )
                out = {
                    "id": rec["id"],
                    "article": rec["article"],
                    "original_highlights": rec["highlights"],
                    "summary": parsed["modified_highlights"],
                    "conclusion": False,
                    "modified_sentence": parsed["modified_sentence"],
                }
            except Exception as e:
                print(f"\n  ⚠ Failed to process id={rec['id']}: {e}")
                error_count += 1
                # Fall back to faithful if GPT fails
                out = {
                    "id": rec["id"],
                    "article": rec["article"],
                    "original_highlights": rec["highlights"],
                    "summary": rec["highlights"],
                    "conclusion": True,
                    "modified_sentence": None,
                    "error": str(e),
                }

            append_jsonl(output_path, out)
            pbar.update(1)

    async with aiohttp.ClientSession() as session:
        tasks = [_modify(session, rec) for rec in todo_modify]
        await asyncio.gather(*tasks)

    pbar.close()
    if error_count:
        print(
            f"  ⚠ {error_count} examples failed and were saved as faithful (conclusion=true)."
        )


async def main():
    parser = argparse.ArgumentParser(
        description="Create a hallucination dataset from CNN/DM subset using GPT 5.2."
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Number of examples to process from cnndm_subset (default: all)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=10,
        help="Max concurrent API requests (default: 10)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Directory for input/output files (default: output)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for selecting which examples to modify (default: 42)",
    )
    args = parser.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "Set the OPENROUTER_API_KEY environment variable before running.\n"
            "  export OPENROUTER_API_KEY='sk-or-...'"
        )

    output_dir = Path(args.output_dir)
    input_path = output_dir / "xsum_subset.jsonl"
    output_path = output_dir / "hallucination_dataset.jsonl"

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    # Load input data
    print(f"Loading data from {input_path} …")
    records = load_jsonl(input_path)
    if args.num_samples is not None:
        records = records[: args.num_samples]
    print(f"  {len(records)} examples loaded.")

    # Randomly select half to modify
    rng = random.Random(args.seed)
    all_ids = [r["id"] for r in records]
    n_modify = len(all_ids) // 2
    modify_ids = set(rng.sample(all_ids, n_modify))

    print(
        f"  {n_modify} will be hallucinated (conclusion=false), "
        f"{len(records) - n_modify} will remain faithful (conclusion=true)."
    )

    t0 = time.time()
    await create_dataset(records, modify_ids, api_key, args.concurrency, output_path)
    elapsed = time.time() - t0

    # Final stats
    results = load_jsonl(output_path)
    n_total = len(results)
    n_hallucinated = sum(1 for r in results if r.get("conclusion") is False)
    n_faithful = sum(1 for r in results if r.get("conclusion") is True)

    print("\n" + "=" * 60)
    print("HALLUCINATION DATASET CREATION COMPLETE")
    print("=" * 60)
    print(f"  Total examples       : {n_total}")
    print(f"  Hallucinated (conclusion=false): {n_hallucinated}")
    print(f"  Faithful     (conclusion=true) : {n_faithful}")
    print(f"  Output file          : {output_path}")
    print(f"  Wall time            : {elapsed / 60:.1f} minutes")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
