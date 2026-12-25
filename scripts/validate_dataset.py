
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"

for split in ["train", "val", "test"]:

    print("\n" + "=" * 60)
    print(f"{split.upper()} VALIDATION")
    print("=" * 60)

    json_path = DATASET / "annotations" / f"{split}.json"
    image_dir = DATASET / split

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    images = data["images"]
    annotations = data["annotations"]

    # Image filename and ID mapping
    image_map = {
        img["id"]: img["file_name"]
        for img in images
    }

    # Annotation distribution
    caption_counts = Counter(
        ann["image_id"] for ann in annotations
    )

    rejected = Counter(
        ann.get("is_rejected", False)
        for ann in annotations
    )

    precanned = Counter(
        ann.get("is_precanned", False)
        for ann in annotations
    )

    # Check missing images
    missing = [
        filename
        for filename in image_map.values()
        if not (image_dir / filename).is_file()
    ]

    # Check extra physical images
    json_files = set(image_map.values())

    physical_files = {
        p.name for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in
        {".jpg", ".jpeg", ".png"}
    }

    extra = physical_files - json_files

    print("JSON images:", len(images))
    print("Annotations:", len(annotations))
    print("Images with 5 captions:",
          sum(count == 5 for count in caption_counts.values()))
    print("Images with other caption counts:",
          sum(count != 5 for count in caption_counts.values()))

    print("\nRejected captions:", dict(rejected))
    print("Predefined captions:", dict(precanned))

    print("\nMissing image files:", len(missing))
    print("Extra physical image files:", len(extra))

    if missing:
        print("First missing files:", missing[:5])

    if extra:
        print("First extra files:", list(extra)[:5])

    print("\nSample captions:")
    for ann in annotations[:3]:
        print(
            f"Image ID: {ann['image_id']} | "
            f"Caption: {ann['caption']} | "
            f"Rejected: {ann.get('is_rejected')} | "
            f"Precanned: {ann.get('is_precanned')}"
        )

print("\nDataset validation completed.")
