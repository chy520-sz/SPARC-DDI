"""CUDA training step shared by the inner and outer cross-modal encoders."""

import torch
import torch.nn.functional as F

from .config import BIO_ALIGN


def require_finite(tensor, context):
    if not torch.isfinite(tensor).all().item():
        raise FloatingPointError(context)


def prefetch(data, loader, executor):
    from collections import deque
    from itertools import islice

    offsets = iter(loader)
    pending = deque(executor.submit(data.batch, idx) for idx in islice(offsets, 4))
    while pending:
        ready = pending.popleft()
        index = next(offsets, None)
        if index is not None:
            pending.append(executor.submit(data.batch, index))
        yield ready.result()


def anchor_train_epoch(model, train, loader, executor, optimizer):
    model.train()
    total = torch.zeros(4, device="cuda", dtype=torch.float64)
    steps, rows = 0, 0
    for h, t, cross, target in prefetch(train, loader, executor):
        h, t, cross, y = (value.cuda(non_blocking=True) for value in (h, t, cross, target))
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            scores, info = model.train_scores(h, t, cross)
            ce = F.cross_entropy(scores.float(), y)
            loss = ce + BIO_ALIGN * info[0]
        loss.backward()
        optimizer.step()
        total.add_(torch.cat((torch.stack((ce, info[0])).detach() * len(y), info[1:].detach())))
        steps += 1
        rows += len(y)
    require_finite(total, "anchor epoch losses")
    require_finite(
        torch.stack(torch._foreach_norm([p.detach() for p in model.parameters()])),
        "anchor epoch model",
    )
    ce, alignment, candidates, masked = total.tolist()
    return dict(
        train_loss=(ce + BIO_ALIGN * alignment) / rows,
        train_ce=ce / rows,
        weighted_alignment=BIO_ALIGN * alignment / rows,
        train_batches=steps,
        train_target_occurrences=int(candidates),
        modal_dropout_fraction=masked / candidates if candidates else None,
    )
