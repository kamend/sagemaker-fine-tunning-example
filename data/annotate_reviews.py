"""
Annotate raw restaurant reviews using Claude API.

Reads raw_reviews.jsonl, sends each review to Claude for structured JSON
extraction, validates the output against our schema, and saves annotated
examples in mlx-lm chat format (train/valid/test splits).
"""

import json
import random
import time
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv
from jsonschema import validate, ValidationError

load_dotenv()

SEED = 42
BATCH_PAUSE = 0.5  # Seconds between API calls to avoid rate limiting

SYSTEM_PROMPT = "You are a restaurant review analyzer. Extract structured information from the review and return valid JSON."

EXTRACTION_PROMPT = """Analyze this restaurant review and extract structured information as JSON.

Return ONLY valid JSON with these exact fields:
- "cuisine": string — primary cuisine type (e.g., "Italian", "Japanese", "Mexican", "American", "Chinese", "Indian", "Thai", "French", "Mediterranean", "Korean", "Vietnamese", "Greek", "BBQ", "Seafood", "Burgers", "Pizza", "Cafe", "Bakery", "Other")
- "rating": integer 1-5 — overall quality (1=terrible, 5=excellent)
- "price_range": string — one of "$", "$$", "$$$", "$$$$"
- "highlights": array of strings — notable dishes, features, or aspects mentioned (1-5 items)
- "sentiment": string — one of "positive", "negative", "mixed"
- "recommended": boolean — whether the reviewer would recommend this place

If the review doesn't contain enough information for a field, make your best inference from context.
If the text is clearly NOT a restaurant/food review, still extract what you can but set cuisine to "Other".

Review:
{review_text}"""

# Load schema for validation
SCHEMA_PATH = Path(__file__).parent / "schema.json"
with open(SCHEMA_PATH) as f:
    OUTPUT_SCHEMA = json.load(f)


def annotate_review(client: Anthropic, review_text: str) -> dict | None:
    """Send a review to Claude and get structured JSON back."""
    try:
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=300,
            messages=[{
                "role": "user",
                "content": EXTRACTION_PROMPT.format(review_text=review_text),
            }],
        )
        raw = response.content[0].text.strip()

        # Strip markdown code fences if present
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1]  # Remove first line
            raw = raw.rsplit("```", 1)[0]  # Remove last fence
            raw = raw.strip()

        parsed = json.loads(raw)
        validate(instance=parsed, schema=OUTPUT_SCHEMA)
        return parsed

    except (json.JSONDecodeError, ValidationError, Exception) as e:
        print(f"  Error: {type(e).__name__}: {e}")
        return None


def format_chat_example(review_text: str, json_output: dict) -> dict:
    """Format as mlx-lm chat training example."""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": review_text},
            {"role": "assistant", "content": json.dumps(json_output)},
        ]
    }


def main():
    random.seed(SEED)
    data_dir = Path(__file__).parent

    # Load raw reviews
    raw_path = data_dir / "raw_reviews.jsonl"
    reviews = [json.loads(line) for line in open(raw_path)]
    print(f"Loaded {len(reviews)} raw reviews")

    # Check for existing progress (resume support)
    annotated_path = data_dir / "annotated_reviews.jsonl"
    done = 0
    if annotated_path.exists():
        done = sum(1 for _ in open(annotated_path))
        print(f"Resuming from {done} already annotated reviews")

    client = Anthropic()

    # Annotate reviews
    failed = 0
    with open(annotated_path, "a") as f:
        for i, review in enumerate(reviews[done:], start=done):
            print(f"[{i + 1}/{len(reviews)}] Annotating ({review['stars']} stars, {len(review['text'])} chars)...", end=" ")

            result = annotate_review(client, review["text"])

            if result is None:
                failed += 1
                print("FAILED")
                continue

            example = format_chat_example(review["text"], result)
            f.write(json.dumps(example) + "\n")
            f.flush()
            print(f"OK — {result['cuisine']}, {result['sentiment']}")

            time.sleep(BATCH_PAUSE)

    # Reload all annotated examples
    examples = [json.loads(line) for line in open(annotated_path)]
    print(f"\nAnnotated: {len(examples)} | Failed: {failed}")

    # Split into train/valid/test (80/10/10)
    random.shuffle(examples)
    n = len(examples)
    train_end = int(n * 0.8)
    valid_end = int(n * 0.9)

    splits = {
        "train.jsonl": examples[:train_end],
        "valid.jsonl": examples[train_end:valid_end],
        "test.jsonl": examples[valid_end:],
    }

    for filename, data in splits.items():
        path = data_dir / filename
        with open(path, "w") as f:
            for ex in data:
                f.write(json.dumps({"messages": ex["messages"]}) + "\n")
        print(f"Saved {filename}: {len(data)} examples")


if __name__ == "__main__":
    main()
