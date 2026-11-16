
from pathlib import Path


DATA_DIR = Path("data")
RAW_TRAIN = DATA_DIR / "raw/amazon-book/train.txt"
PROCESSED_DIR = DATA_DIR / "processed/amazon-book"

NEW_TRAIN = PROCESSED_DIR / "train.txt"
VALID = PROCESSED_DIR / "valid.txt"


def load_interactions(path):
    interactions = set()

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            values = line.split()
            if not values:
                continue

            user_id = int(values[0])

            for item in values[1:]:
                interactions.add((user_id, int(item)))

    return interactions


def main():
    original = load_interactions(RAW_TRAIN)
    train = load_interactions(NEW_TRAIN)
    valid = load_interactions(VALID)

    print("VALIDATION SPLIT CHECK")
    print("------------------------------")
    print(f"Original interactions: {len(original):,}")
    print(f"New training interactions: {len(train):,}")
    print(f"Validation interactions: {len(valid):,}")
    print(f"Training/validation overlap: {len(train & valid):,}")
    print(f"Missing original interactions: {len(original - (train | valid)):,}")
    print(f"Unexpected interactions: {len((train | valid) - original):,}")

    assert not (train & valid)
    assert original == train | valid

    print("\nSUCCESS: Validation split verified!")


if __name__ == "__main__":
    main()
