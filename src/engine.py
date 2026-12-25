
import torch
import torch.nn.functional as F
from tqdm import tqdm


def run_epoch(
    model,
    loader,
    optimizer,
    device,
    pad,
    scaler=None,
    train=True
):
    model.train(train)

    loss_total = 0.0
    tokens_total = 0

    enabled = (
        device.type == "cuda"
        and scaler is not None
        and scaler.is_enabled()
    )

    with torch.enable_grad() if train else torch.no_grad():

        progress = tqdm(loader, leave=False)

        for images, caps in progress:

            images = images.to(device, non_blocking=True)
            caps = caps.to(device, non_blocking=True)

            if train:
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=enabled
            ):

                logits = model(images, caps)

                # Next-token prediction
                target = caps[:, 1:]

                total = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    target.reshape(-1),
                    ignore_index=pad,
                    reduction="sum"
                )

                count = target.ne(pad).sum()

                loss = total / count.clamp_min(1)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Non-finite loss detected. "
                    "Check model outputs and learning rate."
                )

            if train:

                if enabled:

                    scaler.scale(loss).backward()

                    scaler.unscale_(optimizer)

                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        max_norm=1.0
                    )

                    scaler.step(optimizer)
                    scaler.update()

                else:

                    loss.backward()

                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        max_norm=1.0
                    )

                    optimizer.step()

            loss_total += total.detach().item()
            tokens_total += count.item()

            progress.set_postfix(
                loss=f"{loss.item():.4f}"
            )

    return loss_total / max(tokens_total, 1)
