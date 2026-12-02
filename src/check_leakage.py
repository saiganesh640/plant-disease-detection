
from pathlib import Path
from collections import defaultdict
import hashlib
import pandas as pd

DATA_DIR = Path("data/processed")

files = {
    "train": DATA_DIR / "train.csv",
    "validation": DATA_DIR / "validation.csv",
    "test": DATA_DIR / "test.csv"
}

hash_locations = defaultdict(set)
hash_counts = defaultdict(int)

print("CHECKING EXACT DUPLICATES ACROSS DATA SPLITS\n")

for split, csv_path in files.items():
    df = pd.read_csv(csv_path)

    for image_path in df["image_path"]:
        path = Path(image_path)

        digest = hashlib.sha256(path.read_bytes()).hexdigest()

        hash_locations[digest].add(split)
        hash_counts[digest] += 1

cross_split = {
    digest: splits
    for digest, splits in hash_locations.items()
    if len(splits) > 1
}

repeated = {
    digest: count
    for digest, count in hash_counts.items()
    if count > 1
}

print("Total unique image hashes:", len(hash_locations))
print("Repeated image hashes:", len(repeated))
print("Duplicates across different splits:", len(cross_split))

if cross_split:
    print("\nPotential data leakage detected!")

    for digest, splits in list(cross_split.items())[:10]:
        print(digest[:16], ":", ", ".join(sorted(splits)))
else:
    print("\nNo exact duplicate images found across splits.")
