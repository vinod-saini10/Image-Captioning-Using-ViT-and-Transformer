
import torch
import torch.nn.functional as F


@torch.no_grad()
def greedy(model, memory, vocab, max_len):
    seq = [vocab["<bos>"]]

    for _ in range(max_len - 1):
        x = torch.tensor([seq], device=memory.device)

        logits = model.decode(memory, x)[:, -1]
        token = logits.argmax(-1).item()

        seq.append(token)

        if token == vocab["<eos>"]:
            break

    return seq


@torch.no_grad()
def beam(model, memory, vocab, width=5, max_len=40, alpha=0.7):
    """
    Beam Search with:
    - Separate completed and active hypotheses
    - GNMT-style length normalization
    - BOS/PAD token suppression
    - Minimum caption length
    """

    bos = vocab["<bos>"]
    eos = vocab["<eos>"]
    pad = vocab["<pad>"]

    def length_penalty(length):
        return ((5 + length) / 6) ** alpha

    def normalized_score(score, seq):
        generated_length = max(1, len(seq) - 1)
        return score / length_penalty(generated_length)

    # Active hypotheses: (sequence, cumulative log probability)
    active = [([bos], 0.0)]

    # Completed hypotheses: (sequence, cumulative log probability)
    completed = []

    for step in range(max_len - 1):

        candidates = []

        for seq, score in active:

            x = torch.tensor(
                [seq],
                dtype=torch.long,
                device=memory.device
            )

            logits = model.decode(memory, x)[:, -1, :].clone()

            # Do not generate BOS or PAD as normal caption words.
            logits[0, bos] = float("-inf")
            logits[0, pad] = float("-inf")

            # Avoid captions ending immediately.
            if step < 2:
                logits[0, eos] = float("-inf")

            log_probs = F.log_softmax(logits, dim=-1)

            k = min(width, log_probs.size(-1))

            values, indices = torch.topk(log_probs, k=k, dim=-1)

            for value, token in zip(
                values[0].tolist(),
                indices[0].tolist()
            ):

                new_seq = seq + [token]
                new_score = score + value

                if token == eos:
                    completed.append((new_seq, new_score))
                else:
                    candidates.append((new_seq, new_score))

        # Keep the best completed captions separately.
        completed.sort(
            key=lambda item: normalized_score(item[1], item[0]),
            reverse=True
        )
        completed = completed[:width]

        # Select the best active hypotheses for the next step.
        candidates.sort(
            key=lambda item: normalized_score(item[1], item[0]),
            reverse=True
        )

        active = candidates[:width]

        if not active:
            break

    # Prefer a completed caption when one exists.
    if completed:
        best_seq, _ = max(
            completed,
            key=lambda item: normalized_score(item[1], item[0])
        )
        return best_seq

    # Fallback if no hypothesis generated EOS.
    if active:
        best_seq, _ = max(
            active,
            key=lambda item: normalized_score(item[1], item[0])
        )
        return best_seq

    return [bos, eos]


@torch.no_grad()
def nucleus(model, memory, vocab, max_len=40, top_p=0.9, temp=1.0):
    seq = [vocab["<bos>"]]

    for _ in range(max_len - 1):
        x = torch.tensor([seq], device=memory.device)

        logits = model.decode(memory, x)[:, -1, :]
        p = F.softmax(logits / max(temp, 1e-5), dim=-1)

        sorted_p, sorted_indices = torch.sort(p, descending=True)

        remove = sorted_p.cumsum(-1) - sorted_p >= top_p

        sorted_p[remove] = 0
        sorted_p = sorted_p / sorted_p.sum(
            -1, keepdim=True
        ).clamp_min(1e-12)

        token = sorted_indices.gather(
            -1,
            torch.multinomial(sorted_p, 1)
        ).item()

        seq.append(token)

        if token == vocab["<eos>"]:
            break

    return seq


def to_text(ids, vocab):
    inv = {v: k for k, v in vocab.items()}
    words = []

    for i in ids:
        word = inv.get(i, "<unk>")

        if word == "<eos>":
            break

        if word not in ("<bos>", "<pad>"):
            words.append(word)

    return " ".join(words).replace(" .", ".").replace(" ,", ",")


def generate(
    model,
    memory,
    vocab,
    strategy="beam",
    max_len=40,
    width=5,
    alpha=0.7,
    top_p=0.9,
    temp=1.0
):
    if strategy == "greedy":
        ids = greedy(model, memory, vocab, max_len)

    elif strategy == "beam":
        ids = beam(model, memory, vocab, width, max_len, alpha)

    elif strategy == "nucleus":
        ids = nucleus(model, memory, vocab, max_len, top_p, temp)

    else:
        raise ValueError("Use greedy, beam, or nucleus")

    return to_text(ids, vocab)
