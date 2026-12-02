
from pathlib import Path
from PIL import Image, UnidentifiedImageError
from collections import Counter

DATA_DIR = Path("data")

extensions = {".jpg", ".jpeg", ".png", ".bmp"}

total = 0
corrupted = 0
formats = Counter()
dimensions = Counter()

for image_path in DATA_DIR.rglob("*"):
    if image_path.is_file() and image_path.suffix.lower() in extensions:
        total += 1

        try:
            with Image.open(image_path) as img:
                img.verify()

            with Image.open(image_path) as img:
                formats[img.format] += 1
                dimensions[img.size] += 1

        except (UnidentifiedImageError, OSError, ValueError):
            corrupted += 1

print("\nDATASET QUALITY REPORT")
print("----------------------")
print("Total images:", total)
print("Corrupted images:", corrupted)
print("Valid images:", total - corrupted)

print("\nImage formats:")
for fmt, count in formats.items():
    print(fmt, ":", count)

print("\nMost common image dimensions:")
for size, count in dimensions.most_common(10):
    print(size, ":", count)
