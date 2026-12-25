
import json
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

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


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    epoch,
    best_val_loss
):

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_val_loss": best_val_loss
    }

    torch.save(checkpoint, path)


def main():

    print("=" * 60)
    print("VIZWIZ IMAGE CAPTIONING - TRAINING")
    print("=" * 60)

    # --------------------------------------------------
    # 1. Setup
    # --------------------------------------------------

    set_seed(C.SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nDevice:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    C.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    C.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # 2. Load official train and validation splits
    # --------------------------------------------------

    train_names, train_annotations = load_split("train")

    val_names, val_annotations = load_split("val")

    print("\nTraining images:", len(train_names))
    print("Validation images:", len(val_names))

    # --------------------------------------------------
    # 3. Build vocabulary using training data only
    # --------------------------------------------------

    vocab = make_vocab(
        train_annotations,
        train_names,
        C.MIN_WORD_FREQ
    )

    print("\nVocabulary size:", len(vocab))

    with open(C.VOCAB_FILE, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)

    print("Vocabulary saved:", C.VOCAB_FILE)

    # --------------------------------------------------
    # 4. Create datasets
    # --------------------------------------------------

    # Training: one random caption per image per epoch
    train_dataset = CaptionDataset(
        image_dir=C.TRAIN_IMAGE_DIR,
        image_names=train_names,
        annotations=train_annotations,
        vocabulary=vocab,
        max_length=C.MAX_LENGTH,
        train=True,
        one_caption_per_image=True
    )

    # Validation: retain all valid image-caption pairs
    val_dataset = CaptionDataset(
        image_dir=C.VAL_IMAGE_DIR,
        image_names=val_names,
        annotations=val_annotations,
        vocabulary=vocab,
        max_length=C.MAX_LENGTH,
        train=False
    )

    print("\nTraining samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))

    # --------------------------------------------------
    # 5. Create DataLoaders
    # --------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=C.BATCH_SIZE,
        shuffle=True,
        num_workers=C.NUM_WORKERS,
        pin_memory=C.PIN_MEMORY,
        persistent_workers=(
            C.PERSISTENT_WORKERS and C.NUM_WORKERS > 0
        ),
        collate_fn=lambda batch: collate(batch, vocab[PAD])
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=C.BATCH_SIZE,
        shuffle=False,
        num_workers=C.NUM_WORKERS,
        pin_memory=C.PIN_MEMORY,
        persistent_workers=(
            C.PERSISTENT_WORKERS and C.NUM_WORKERS > 0
        ),
        collate_fn=lambda batch: collate(batch, vocab[PAD])
    )

    # --------------------------------------------------
    # 6. Initialize model
    # --------------------------------------------------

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

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\nTotal parameters:", f"{total_params:,}")
    print("Trainable parameters:", f"{trainable_params:,}")

    # --------------------------------------------------
    # 7. Optimizer and scheduler
    # --------------------------------------------------

    optimizer = AdamW(
        [
            p for p in model.parameters()
            if p.requires_grad
        ],
        lr=C.LR,
        weight_decay=C.WEIGHT_DECAY
    )

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    # --------------------------------------------------
    # 8. Mixed precision training
    # --------------------------------------------------

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(device.type == "cuda" and C.AMP)
    )

    # --------------------------------------------------
    # 9. Training history and early stopping
    # --------------------------------------------------

    history = {
        "train_loss": [],
        "val_loss": [],
        "learning_rate": []
    }

    best_val_loss = float("inf")
    patience_counter = 0

    print("\nStarting training...")
    print("=" * 60)

    # --------------------------------------------------
    # 10. Training loop
    # --------------------------------------------------

    for epoch in range(1, C.EPOCHS + 1):

        print(f"\nEpoch [{epoch}/{C.EPOCHS}]")
        print("-" * 60)

        # Training
        train_loss = run_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            pad=vocab[PAD],
            scaler=scaler,
            train=True
        )

        # Validation
        val_loss = run_epoch(
            model=model,
            loader=val_loader,
            optimizer=None,
            device=device,
            pad=vocab[PAD],
            scaler=None,
            train=False
        )

        # Update learning rate scheduler
        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        print(f"\nTrain Loss: {train_loss:.4f}")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Learning Rate: {current_lr:.7f}")

        # Store history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["learning_rate"].append(current_lr)

        # Save training history
        with open(
            C.HISTORY_FILE,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                history,
                f,
                indent=4
            )

        # Save latest checkpoint
        save_checkpoint(
            C.LAST_CHECKPOINT,
            model,
            optimizer,
            scheduler,
            epoch,
            best_val_loss
        )

        # Save best checkpoint
        if val_loss < best_val_loss:

            best_val_loss = val_loss
            patience_counter = 0

            save_checkpoint(
                C.BEST_CHECKPOINT,
                model,
                optimizer,
                scheduler,
                epoch,
                best_val_loss
            )

            print("Best model checkpoint saved!")

        else:

            patience_counter += 1

            print(
                f"No improvement: "
                f"{patience_counter}/{C.PATIENCE}"
            )

        # Early stopping
        if patience_counter >= C.PATIENCE:

            print("\nEarly stopping triggered.")
            break

        print("-" * 60)

    # --------------------------------------------------
    # 11. Training completed
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)

    print("Best validation loss:", f"{best_val_loss:.4f}")
    print("Best checkpoint:", C.BEST_CHECKPOINT)
    print("Last checkpoint:", C.LAST_CHECKPOINT)
    print("Vocabulary:", C.VOCAB_FILE)
    print("Training history:", C.HISTORY_FILE)

    if device.type == "cuda":

        print(
            "Peak GPU memory:",
            round(
                torch.cuda.max_memory_allocated() / 1024**3,
                2
            ),
            "GB"
        )


if __name__ == "__main__":
    main()
