
from pathlib import Path

DATA_DIR = Path("data/raw/amazon-book")

TRAIN_FILE = DATA_DIR / "train.txt"
TEST_FILE = DATA_DIR / "test.txt"
USER_FILE = DATA_DIR / "user_list.txt"
ITEM_FILE = DATA_DIR / "item_list.txt"


def load_interactions(file_path):
    interactions = set()
    user_count = 0

    with open(file_path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            values = line.strip().split()

            if len(values) < 1:
                raise ValueError(
                    f"Invalid or empty line {line_number}: {file_path}"
                )
            user_id = int(values[0])
            item_ids = [int(item) for item in values[1:]]

            for item_id in item_ids:
                interactions.add((user_id, item_id))

            user_count += 1

    return interactions, user_count


def main():
    print("Starting Amazon-Book dataset validation...\n")

    for file_path in [TRAIN_FILE, TEST_FILE, USER_FILE, ITEM_FILE]:
        if not file_path.exists():
            raise FileNotFoundError(f"Missing file: {file_path}")

    train, train_users = load_interactions(TRAIN_FILE)
    test, test_users = load_interactions(TEST_FILE)

    with open(USER_FILE, "r", encoding="utf-8") as file:
        user_mapping_count = sum(1 for _ in file) - 1

    with open(ITEM_FILE, "r", encoding="utf-8") as file:
        item_mapping_count = sum(1 for _ in file) - 1

    print("DATASET STATISTICS")
    print("-------------------------")
    print(f"Training users: {train_users:,}")
    print(f"Test users: {test_users:,}")
    print(f"Mapped users: {user_mapping_count:,}")
    print(f"Mapped items: {item_mapping_count:,}")
    print(f"Training interactions: {len(train):,}")
    print(f"Test interactions: {len(test):,}")

    train_user_ids = {user for user, item in train}
    test_user_ids = {user for user, item in test}

    all_user_ids = train_user_ids | test_user_ids
    all_item_ids = {item for user, item in train | test}

    print("\nINTEGRITY CHECKS")
    print("-------------------------")
    print(f"Training/test overlap: {len(train & test):,}")
    print(f"Unique users: {len(all_user_ids):,}")
    print(f"Unique items: {len(all_item_ids):,}")

    assert train_users == user_mapping_count
    assert test_users == user_mapping_count
    assert all(0 <= user < user_mapping_count for user in all_user_ids)
    assert all(0 <= item < item_mapping_count for item in all_item_ids)
    assert not (train & test), "Training and test interactions overlap!"

    print("\nSUCCESS: All validation checks passed!")


if __name__ == "__main__":
    main()
