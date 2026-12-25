
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ANNOTATION_DIR = PROJECT_ROOT / "dataset" / "annotations"

IMAGE_DIRS = {
    "train": PROJECT_ROOT / "dataset" / "train",
    "val": PROJECT_ROOT / "dataset" / "val",
    "test": PROJECT_ROOT / "dataset" / "test",
}

for split in ["train", "val", "test"]:
    annotation_path = ANNOTATION_DIR / f"{split}.json"
    image_dir = IMAGE_DIRS[split]

    print("\n" + "=" * 55)
    print(f"{split.upper()} DATASET")
    print("=" * 55)

    print("Annotation:", annotation_path)
    print("Annotation exists:", annotation_path.exists())
    print("Image directory:", image_dir)
    print("Image directory exists:", image_dir.exists())

    if not annotation_path.exists():
        print("ERROR: Annotation file not found!")
        continue

    with open(annotation_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    images = data.get("images", [])
    annotations = data.get("annotations", [])

    print("Total images:", len(images))
    print("Total annotations:", len(annotations))

    if images:
        print("\nSample image:")
        print(json.dumps(images[0], indent=4))

    if annotations:
        print("\nSample annotation:")
        print(json.dumps(annotations[0], indent=4))

    if image_dir.exists():
        count = sum(
            1 for p in image_dir.iterdir()
            if p.is_file() and p.suffix.lower() in
            {".jpg", ".jpeg", ".png"}
        )
        print("Physical images:", count)
