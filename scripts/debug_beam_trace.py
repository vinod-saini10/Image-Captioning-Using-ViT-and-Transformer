
import torch
import torch.nn.functional as F

from PIL import Image
from src import config as C
from src.data import transform
from src.inference import load_model
from src.decoding import to_text

IMAGE_PATH = "dataset/test/VizWiz_test_00000091.jpg"
WIDTH = 5
MAX_LEN = 40
ALPHA = 0.7

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model, vocab = load_model(C.BEST_CHECKPOINT, device)

with Image.open(IMAGE_PATH) as image:
    image = image.convert("RGB")
    x = transform()(image).unsqueeze(0).to(device)

with torch.no_grad():
    memory = model.encode_image(x)

bos = vocab["<bos>"]
eos = vocab["<eos>"]
pad = vocab["<pad>"]


def penalty(length):
    return ((5 + length) / 6) ** ALPHA


def normalized(score, seq):
    return score / penalty(max(1, len(seq) - 1))


active = [([bos], 0.0)]
completed = []

for step in range(MAX_LEN - 1):

    candidates = []

    for seq, score in active:

        x = torch.tensor([seq], device=device)

        logits = model.decode(memory, x)[:, -1, :].clone()

        logits[0, bos] = float("-inf")
        logits[0, pad] = float("-inf")

        if step < 2:
            logits[0, eos] = float("-inf")

        log_probs = F.log_softmax(logits, dim=-1)

        values, indices = torch.topk(
            log_probs, min(WIDTH, log_probs.size(-1)), dim=-1
        )

        for value, token in zip(
            values[0].tolist(), indices[0].tolist()
        ):
            new_seq = seq + [token]
            new_score = score + value

            if token == eos:
                completed.append((new_seq, new_score))
            else:
                candidates.append((new_seq, new_score))

    completed.sort(
        key=lambda z: normalized(z[1], z[0]),
        reverse=True
    )
    completed = completed[:WIDTH]

    candidates.sort(
        key=lambda z: normalized(z[1], z[0]),
        reverse=True
    )

    active = candidates[:WIDTH]

    print(f"\n========== STEP {step + 1} ==========")

    for seq, score in active:
        print(
            f"ACTIVE | {to_text(seq, vocab):75s} "
            f"| raw={score:.4f} | norm={normalized(score, seq):.4f}"
        )

    for seq, score in completed:
        print(
            f"DONE   | {to_text(seq, vocab):75s} "
            f"| raw={score:.4f} | norm={normalized(score, seq):.4f}"
        )

    if not active:
        break
