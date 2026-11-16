
from pathlib import Path
import random

# Project paths
DATA_DIR = Path("data/raw/amazon-book")
OUTPUT_DIR = Path("data/processed/amazon-book")

TRAIN_FILE = DATA_DIR / "train.txt"
TRAIN_OUTPUT = OUTPUT_DIR / "train.txt"
VALID_OUTPUT = OUTPUT_DIR / "valid.txt"

# Experiment settings
VALIDATION_RATIO = 0.10
RANDOM_SEED = 42


def load_training_data(file_path):
    """Load user-item interactions from the original training file."""
    user_interactions = {}

    with open(file_path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            values = line.strip().split()

            if not values:
                raise ValueError(f"Empty line at {line_number}")

            user_id = int(values[0])
            item_ids = [int(item) for item in values[1:]]

            if user_id in user_interactions:
                raise ValueError(f"Duplicate user record: {user_id}")

            user_interactions[user_id] = item_ids

    return user_interactions


def create_split(user_interactions):
    """Split training interactions into train and validation sets."""
    rng = random.Random(RANDOM_SEED)

    new_train = {}
    validation = {}

    for user_id, items in user_interactions.items():
        items = list(items)
        rng.shuffle(items)

        # Keep at least one interaction in training.
        if len(items) <= 1:
            new_train[user_id] = items
            validation[user_id] = []
            continue

        validation_count = max(
            1, int(len(items) * VALIDATION_RATIO)
        )

        validation_count = min(validation_count, len(items) - 1)

        validation[user_id] = items[:validation_count]
        new_train[user_id] = items[validation_count:]

    return new_train, validation


def save_interactions(file_path, user_interactions):
    """Save user-item interactions in LightGCN text format."""
    with open(file_path, "w", encoding="utf-8") as file:
        for user_id in sorted(user_interactions):
            items = user_interactions[user_id]
            line = str(user_id)

            if items:
                line += " " + " ".join(map(str, items))

            file.write(line + "\n")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading original training data...")
    original_train = load_training_data(TRAIN_FILE)

    print("Creating training/validation split...")
    new_train, validation = create_split(original_train)

    print("Saving processed files...")
    save_interactions(TRAIN_OUTPUT, new_train)
    save_interactions(VALID_OUTPUT, validation)

    original_count = sum(len(items) for items in original_train.values())
    train_count = sum(len(items) for items in new_train.values())
    valid_count = sum(len(items) for items in validation.values())

    print("\nSPLIT RESULTS")
    print("-------------------------")
    print(f"Original training interactions: {original_count:,}")
    print(f"New training interactions: {train_count:,}")
    print(f"Validation interactions: {valid_count:,}")
    print(f"Users: {len(original_train):,}")
    print(f"Validation ratio: {VALIDATION_RATIO:.0%}")
    print(f"Random seed: {RANDOM_SEED}")

    assert train_count + valid_count == original_count
    assert train_count > 0
    assert valid_count > 0

    print("\nSUCCESS: Training and validation files created!")


if __name__ == "__main__":
    main()
