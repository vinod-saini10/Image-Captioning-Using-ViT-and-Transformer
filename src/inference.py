
import argparse
import json
import torch

from PIL import Image

from . import config as C
from .data import transform
from .model import ImageCaptioner
from .decoding import generate


def load_model(path, device):

    # 1. Load trained checkpoint
    ck = torch.load(
        path,
        map_location=device,
        weights_only=False
    )

    # 2. Load vocabulary separately
    with open(C.VOCAB_FILE, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    # 3. Initialize model using training configuration
    model = ImageCaptioner(
        vocab_size=len(vocab),
        pad_idx=vocab["<pad>"],
        embed_dim=C.EMBED_DIM,
        heads=C.HEADS,
        layers=C.DECODER_LAYERS,
        ff_dim=C.FF_DIM,
        dropout=C.DROPOUT,
        freeze_vit=C.FREEZE_VIT
    ).to(device)

    # 4. Load trained model weights
    model.load_state_dict(ck["model_state_dict"])

    # 5. Set evaluation mode
    model.eval()

    return model, vocab


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        required=True
    )

    parser.add_argument(
        "--strategy",
        choices=["greedy", "beam", "nucleus"],
        default="beam"
    )

    parser.add_argument(
        "--checkpoint",
        default=str(C.BEST_CHECKPOINT)
    )

    args = parser.parse_args()

    # Device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # Load model and vocabulary
    model, vocab = load_model(
        args.checkpoint,
        device
    )

    print("Model loaded successfully!")
    print("Vocabulary size:", len(vocab))

    # Load and preprocess image
    with Image.open(args.image) as im:

        image = im.convert("RGB")

        x = transform()(image).unsqueeze(0).to(device)

    # Generate caption
    with torch.no_grad():

        memory = model.encode_image(x)

        caption = generate(
            model,
            memory,
            vocab,
            args.strategy,
            C.MAX_LENGTH,
            C.BEAM_WIDTH,
            C.LENGTH_PENALTY,
            C.TOP_P,
            C.TEMPERATURE
        )

    print("\nGenerated Caption:")
    print(caption)


if __name__ == "__main__":
    main()
