
import torch
from torch.utils.data import DataLoader, Subset
from torch.optim import AdamW

from src import config as C
from src.data import (
    load_split,
    make_vocab,
    CaptionDataset,
    collate,
    PAD
)
from src.model import ImageCaptioner
from src.engine import run_epoch


def main():

    print("Starting real-data training smoke test...")

    # Device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # Load actual training data
    train_names, train_annotations = load_split("train")

    # Build vocabulary using training captions
    vocab = make_vocab(
        train_annotations,
        train_names,
        C.MIN_WORD_FREQ
    )

    print("Vocabulary size:", len(vocab))

    # Use only two images
    small_names = train_names[:2]

    # One randomly selected caption per image
    dataset = CaptionDataset(
        image_dir=C.TRAIN_IMAGE_DIR,
        image_names=small_names,
        annotations=train_annotations,
        vocabulary=vocab,
        max_length=C.MAX_LENGTH,
        train=True,
        one_caption_per_image=True
    )

    # Use two samples for the smoke test
    small_dataset = Subset(
        dataset,
        range(min(2, len(dataset)))
    )

    loader = DataLoader(
        small_dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
        collate_fn=lambda batch: collate(batch, vocab[PAD]),
        pin_memory=C.PIN_MEMORY
    )

    print("Smoke-test samples:", len(small_dataset))

    # Build model
    model = ImageCaptioner(
        vocab_size=len(vocab),
        pad_idx=vocab[PAD],
        embed_dim=C.EMBED_DIM,
        heads=C.HEADS,
        layers=C.DECODER_LAYERS,
        ff_dim=C.FF_DIM,
        dropout=C.DROPOUT,
        freeze_vit=C.FREEZE_VIT
    ).to(device)

    # Optimizer
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=C.LR,
        weight_decay=C.WEIGHT_DECAY
    )

    # Mixed precision scaler
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(device.type == "cuda" and C.AMP)
    )

    # Run forward pass, loss, backward pass and optimizer step
    loss = run_epoch(
        model,
        loader,
        optimizer,
        device,
        vocab[PAD],
        scaler,
        train=True
    )

    print("\nSmoke-test loss:", loss)

    # GPU memory usage
    if device.type == "cuda":
        print(
            "GPU memory allocated:",
            round(
                torch.cuda.memory_allocated() / 1024**3,
                2
            ),
            "GB"
        )

    print("\nREAL-DATA TRAINING TEST SUCCESSFUL!")


if __name__ == "__main__":
    main()
