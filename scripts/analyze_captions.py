
import json
from collections import Counter

PATH = "dataset/annotations/train.json"

with open(PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

annotations = data["annotations"]

quality_terms = [
    "quality issues are too severe",
    "too blurry",
    "too dark",
    "unable to see",
    "cannot see",
    "not clear",
    "unrecognizable",
    "out of focus"
]

total = len(annotations)
rejected_count = 0
precanned_count = 0
quality_count = 0

quality_examples = []

for ann in annotations:
    caption = str(ann.get("caption", "")).strip().lower()

    rejected = ann.get("is_rejected", False)
    precanned = ann.get("is_precanned", False)

    if isinstance(rejected, str):
        rejected = rejected.lower() in ("true", "1", "yes")

    if isinstance(precanned, str):
        precanned = precanned.lower() in ("true", "1", "yes")

    if rejected:
        rejected_count += 1

    if precanned:
        precanned_count += 1

    if any(term in caption for term in quality_terms):
        quality_count += 1

        if len(quality_examples) < 20:
            quality_examples.append({
                "caption": caption,
                "rejected": rejected,
                "precanned": precanned
            })

print("\n========== TRAIN ANNOTATION ANALYSIS ==========")
print("Total annotations:", total)
print("Rejected annotations:", rejected_count)
print("Precanned annotations:", precanned_count)
print("Quality-related annotations:", quality_count)

print("\n========== QUALITY CAPTION EXAMPLES ==========")

for item in quality_examples:
    print("\nCaption:", item["caption"])
    print("Rejected:", item["rejected"])
    print("Precanned:", item["precanned"])

print("\n========== MOST COMMON CAPTIONS ==========")

counts = Counter(
    str(a.get("caption", "")).strip().lower()
    for a in annotations
)

for caption, count in counts.most_common(20):
    print(f"{count:5d} | {caption}")
