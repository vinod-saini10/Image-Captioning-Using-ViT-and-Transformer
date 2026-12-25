
import json
import re
import random

from pathlib import Path
from collections import Counter

from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.models import ViT_B_16_Weights


# ============================================================
# SPECIAL TOKENS
# ============================================================

PAD = "<pad>"
UNK = "<unk>"
BOS = "<bos>"
EOS = "<eos>"


# ============================================================
# TOKENIZATION
# ============================================================

def tokenize(sentence):
    """
    Convert a caption into lowercase word and punctuation tokens.
    """
    return re.findall(r"[a-z0-9]+|[^\w\s]", str(sentence).lower())


# ============================================================
# ANNOTATION HELPERS
# ============================================================

def _to_bool(value):
    """
    Safely convert JSON boolean-like values to Python bool.
    """
    if isinstance(value, bool):
        return value

    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}

    return bool(value)


def load_annotations(
    annotation_path,
    include_rejected=False,
    include_precanned=True
):
    """
    Load VizWiz COCO-style annotations.

    Returns:
        {
            "image_filename.jpg": [
                "caption one",
                "caption two"
            ]
        }

    Rejected captions are excluded by default.
    Non-rejected predefined captions are retained by default.
    """

    annotation_path = Path(annotation_path)

    if not annotation_path.exists():
        raise FileNotFoundError(
            f"Annotation file not found: {annotation_path}"
        )

    with annotation_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError("Expected a COCO-style JSON dictionary.")

    if "images" not in data or "annotations" not in data:
        raise ValueError(
            "JSON must contain 'images' and 'annotations' keys."
        )

    images = data["images"]
    annotations = data["annotations"]

    # Map image ID -> image filename
    image_id_to_name = {}

    for image in images:
        image_id = image.get("id")
        filename = image.get("file_name")

        if image_id is None or not filename:
            continue

        image_id_to_name[image_id] = Path(filename).name

    result = {}

    for annotation in annotations:

        # Exclude rejected captions
        rejected = _to_bool(
            annotation.get("is_rejected", False)
        )

        if rejected and not include_rejected:
            continue

        # Optionally exclude predefined captions
        precanned = _to_bool(
            annotation.get("is_precanned", False)
        )

        if precanned and not include_precanned:
            continue

        image_id = annotation.get("image_id")
        caption = annotation.get("caption")

        if image_id not in image_id_to_name:
            continue

        if not isinstance(caption, str) or not caption.strip():
            continue

        filename = image_id_to_name[image_id]

        result.setdefault(filename, []).append(caption.strip())

    if not result:
        raise ValueError(
            f"No valid captions found in {annotation_path}"
        )

    return result


# ============================================================
# LOAD OFFICIAL VIZWIZ SPLIT
# ============================================================

def load_split(
    split,
    include_rejected=None,
    include_precanned=None
):
    """
    Load one official VizWiz split.

    Returns:
        image_names: list of valid image filenames
        annotations: filename -> list of captions
    """

    from . import config as C

    # Use config settings unless explicitly overridden.
    if include_rejected is None:
        include_rejected = not C.EXCLUDE_REJECTED_CAPTIONS

    if include_precanned is None:
        include_precanned = C.KEEP_PRECANNED_CAPTIONS

    split_paths = {
        "train": (
            C.TRAIN_IMAGE_DIR,
            C.TRAIN_ANNOTATION_FILE
        ),
        "val": (
            C.VAL_IMAGE_DIR,
            C.VAL_ANNOTATION_FILE
        ),
        "test": (
            C.TEST_IMAGE_DIR,
            C.TEST_ANNOTATION_FILE
        )
    }

    if split not in split_paths:
        raise ValueError(
            f"Unknown split: {split}. Use train, val or test."
        )

    image_dir, annotation_file = split_paths[split]

    if not image_dir.is_dir():
        raise FileNotFoundError(
            f"Image directory not found: {image_dir}"
        )

    annotations = load_annotations(
        annotation_file,
        include_rejected=include_rejected,
        include_precanned=include_precanned
    )

    image_names = sorted(
        filename
        for filename in annotations
        if (image_dir / filename).is_file()
    )

    if not image_names:
        raise ValueError(
            f"No usable image-caption pairs found in {split} split."
        )

    missing = set(annotations) - set(image_names)

    if missing:
        print(
            f"[WARNING] {len(missing)} annotated images missing "
            f"from {split} image directory."
        )

    print(f"\n{split.upper()} DATASET")
    print("Valid images:", len(image_names))
    print(
        "Valid captions:",
        sum(len(annotations[name]) for name in image_names)
    )

    return image_names, annotations


# ============================================================
# VOCABULARY
# ============================================================

def make_vocab(annotations, image_names, min_freq=2):

    counter = Counter()

    for filename in image_names:
        for caption in annotations.get(filename, []):
            counter.update(tokenize(caption))

    special_tokens = [PAD, UNK, BOS, EOS]

    words = sorted(
        word
        for word, count in counter.items()
        if count >= min_freq
    )

    vocabulary = {
        token: index
        for index, token in enumerate(special_tokens + words)
    }

    return vocabulary


# ============================================================
# CAPTION ENCODING
# ============================================================

def encode(caption, vocabulary, max_length):

    tokens = tokenize(caption)

    token_ids = [
        vocabulary[BOS]
    ]

    token_ids.extend(
        vocabulary.get(token, vocabulary[UNK])
        for token in tokens[:max_length - 2]
    )

    token_ids.append(vocabulary[EOS])

    return token_ids


# ============================================================
# IMAGE TRANSFORMS
# ============================================================

def transform(train=False):

    weights = ViT_B_16_Weights.DEFAULT
    mean = weights.transforms().mean
    std = weights.transforms().std

    if train:
        # No horizontal flip: VizWiz images can contain text.
        return transforms.Compose([
            transforms.Resize(256),
            transforms.RandomCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])

    return weights.transforms()


# ============================================================
# TRAINING / VALIDATION DATASET
# ============================================================

class CaptionDataset(Dataset):

    def __init__(
        self,
        image_dir,
        image_names,
        annotations,
        vocabulary,
        max_length,
        train=False,
        one_caption_per_image=False
    ):

        self.root = Path(image_dir)
        self.vocab = vocabulary
        self.max_length = max_length
        self.tf = transform(train)

        self.annotations = annotations
        self.one_caption_per_image = one_caption_per_image

        self.items = []

        for filename in image_names:

            captions = annotations.get(filename, [])

            if not captions:
                continue

            if one_caption_per_image:
                self.items.append(filename)

            else:
                for caption in captions:
                    self.items.append((filename, caption))

        if not self.items:
            raise ValueError("CaptionDataset contains no samples.")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):

        if self.one_caption_per_image:

            filename = self.items[index]

            captions = self.annotations[filename]

            # Randomly select one caption for this image.
            caption = random.choice(captions)

        else:

            filename, caption = self.items[index]

        image_path = self.root / filename

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = self.tf(image)

        caption_ids = encode(
            caption,
            self.vocab,
            self.max_length
        )

        return (
            image,
            torch.tensor(caption_ids, dtype=torch.long)
        )


# ============================================================
# IMAGE-ONLY DATASET FOR INFERENCE / EVALUATION
# ============================================================

class ImageDataset(Dataset):

    def __init__(self, image_dir, image_names):

        self.root = Path(image_dir)
        self.image_names = image_names
        self.tf = transform(train=False)

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, index):

        filename = self.image_names[index]
        image_path = self.root / filename

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = self.tf(image)

        return image, filename


# ============================================================
# BATCH COLLATION
# ============================================================

def collate(batch, pad_index):

    images, captions = zip(*batch)

    max_caption_length = max(
        len(caption) for caption in captions
    )

    padded_captions = torch.full(
        (len(captions), max_caption_length),
        pad_index,
        dtype=torch.long
    )

    for index, caption in enumerate(captions):

        padded_captions[index, :len(caption)] = caption

    return torch.stack(images), padded_captions
