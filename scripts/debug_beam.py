
import torch
import torch.nn.functional as F

from PIL import Image
from src import config as C
from src.data import transform
from src.inference import load_model

IMAGE_PATH = "dataset/test/VizWiz_test_00000091.jpg"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model, vocab = load_model(C.BEST_CHECKPOINT, device)

with Image.open(IMAGE_PATH) as image:
    image = image.convert("RGB")
    x = transform()(image).unsqueeze(0).to(device)

with torch.no_grad():
    memory = model.encode_image(x)

    seq = [vocab["<bos>"]]

    print("\nBEAM SEARCH TOKEN DIAGNOSTIC\n")

    for step in range(15):
        tokens = torch.tensor([seq], device=device)

        logits = model.decode(memory, tokens)[:, -1, :]
        probabilities = F.softmax(logits, dim=-1)

        values, indices = torch.topk(probabilities, 5, dim=-1)

        print(f"\nStep {step + 1}:")

        for probability, index in zip(
            values[0].tolist(),
            indices[0].tolist()
        ):
            word = next(
                (w for w, i in vocab.items() if i == index),
                "<unknown>"
            )
            print(f"  {word:20s} {probability:.4f}")

        next_token = indices[0, 0].item()
        seq.append(next_token)

        if next_token == vocab["<eos>"]:
            break
