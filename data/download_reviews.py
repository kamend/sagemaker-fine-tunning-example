"""
Download and sample restaurant reviews from the Yelp dataset.

Loads Yelp/yelp_review_full from HuggingFace, filters for restaurant-related
reviews using keyword matching, and saves a balanced sample for annotation.
"""

import json
import random
from pathlib import Path
from datasets import load_dataset

# Restaurant-related keywords for filtering
FOOD_KEYWORDS = {
    "restaurant", "food", "meal", "dinner", "lunch", "breakfast", "brunch",
    "appetizer", "entree", "dessert", "menu", "chef", "waiter", "waitress",
    "server", "table", "reservation", "cuisine", "dish", "plate",
    "pizza", "pasta", "sushi", "burger", "steak", "tacos", "soup", "salad",
    "sandwich", "chicken", "beef", "pork", "seafood", "fish", "shrimp",
    "rice", "noodles", "curry", "wine", "beer", "cocktail", "drinks",
    "delicious", "tasty", "flavorful", "bland", "overcooked", "undercooked",
    "dine", "dining", "eat", "eaten", "ate", "kitchen", "cook",
}

TARGET_SAMPLE_SIZE = 500
MIN_REVIEW_LENGTH = 80    # Skip very short reviews (not enough signal)
MAX_REVIEW_LENGTH = 2000  # Skip extremely long reviews (noisy for training)
SEED = 42


def is_restaurant_review(text: str) -> bool:
    """Check if a review is likely about a restaurant/food establishment."""
    text_lower = text.lower()
    # Require at least 2 food-related keywords to reduce false positives
    matches = sum(1 for kw in FOOD_KEYWORDS if kw in text_lower)
    return matches >= 2


def main():
    random.seed(SEED)
    output_dir = Path(__file__).parent

    print("Loading Yelp dataset from HuggingFace...")
    dataset = load_dataset("Yelp/yelp_review_full", split="train")
    print(f"Total reviews in dataset: {len(dataset):,}")

    # Filter for restaurant reviews with appropriate length
    print("Filtering for restaurant reviews...")
    candidates = []
    for i, example in enumerate(dataset):
        text = example["text"]
        label = example["label"]  # 0-4 mapping to 1-5 stars

        if MIN_REVIEW_LENGTH <= len(text) <= MAX_REVIEW_LENGTH and is_restaurant_review(text):
            candidates.append({
                "text": text,
                "stars": label + 1,  # Convert 0-4 to 1-5
            })

        # Progress indicator
        if (i + 1) % 100_000 == 0:
            print(f"  Scanned {i + 1:,} reviews, found {len(candidates):,} restaurant reviews so far")

    print(f"Found {len(candidates):,} restaurant reviews matching criteria")

    # Sample with balanced star distribution
    # Group by stars, sample proportionally
    by_stars = {s: [] for s in range(1, 6)}
    for c in candidates:
        by_stars[c["stars"]].append(c)

    print("\nDistribution in candidates:")
    for stars, reviews in sorted(by_stars.items()):
        print(f"  {stars} stars: {len(reviews):,}")

    # Sample ~100 per star rating for balance
    per_star = TARGET_SAMPLE_SIZE // 5
    sampled = []
    for stars in range(1, 6):
        pool = by_stars[stars]
        n = min(per_star, len(pool))
        sampled.extend(random.sample(pool, n))

    random.shuffle(sampled)
    print(f"\nSampled {len(sampled)} reviews (balanced across star ratings)")

    # Save raw reviews for annotation
    output_path = output_dir / "raw_reviews.jsonl"
    with open(output_path, "w") as f:
        for review in sampled:
            f.write(json.dumps(review) + "\n")

    print(f"Saved to {output_path}")

    # Show a few examples
    print("\n--- Sample reviews ---")
    for review in sampled[:3]:
        text_preview = review["text"][:150] + "..." if len(review["text"]) > 150 else review["text"]
        print(f"\n[{review['stars']} stars] {text_preview}")


if __name__ == "__main__":
    main()
