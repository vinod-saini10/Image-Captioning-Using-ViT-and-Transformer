
import torch
from src import config as C
from src.model import ImageCaptioner


def main():
    print("Starting model test...", flush=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    model = ImageCaptioner(
        vocab_size=10000,
        pad_idx=0,
        embed_dim=C.EMBED_DIM,
        heads=C.HEADS,
        layers=C.DECODER_LAYERS,
        ff_dim=C.FF_DIM,
        dropout=C.DROPOUT,
        freeze_vit=C.FREEZE_VIT
    ).to(device)

    print("Model loaded successfully.")

    images = torch.randn(2, 3, 224, 224).to(device)
    captions = torch.randint(1, 10000, (2, 12)).to(device)

    with torch.no_grad():
        memory = model.encode_image(images)
        logits = model(images, captions)

    print("Image feature shape:", memory.shape)
    print("Output logits shape:", logits.shape)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    print("Total parameters:", total)
    print("Trainable parameters:", trainable)

    print("\nMODEL TEST SUCCESSFUL!")


if __name__ == "__main__":
    main()
