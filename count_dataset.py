
from pathlib import Path

data_path = Path("data")

image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

print("\nPLANT DISEASE DATASET IMAGE COUNTS\n")

for plant_folder in sorted(data_path.iterdir()):
    if plant_folder.is_dir():
        for disease_folder in sorted(plant_folder.iterdir()):
            if disease_folder.is_dir():
                count = sum(
                    1 for file in disease_folder.rglob("*")
                    if file.is_file()
                    and file.suffix.lower() in image_extensions
                )

                print(f"{plant_folder.name}/{disease_folder.name}: {count} images")
