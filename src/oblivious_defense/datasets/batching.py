import torch
import torch.nn.functional as F


def iterate_minibatches(x, y, batch_size, shuffle=True, generator=None):
    order = torch.randperm(len(y), generator=generator) if shuffle else torch.arange(len(y))
    order = order.to(x.device)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        yield x[idx], y[idx]


def random_crop_flip(x, pad=0, flip=False, generator=None):
    """Batched random-crop (zero padding) and horizontal flip, run on whatever device x is on."""
    b, c, h, w = x.shape
    device = x.device
    if pad:
        padded = F.pad(x, (pad, pad, pad, pad))
        dy = torch.randint(0, 2 * pad + 1, (b,), generator=generator).to(device)
        dx = torch.randint(0, 2 * pad + 1, (b,), generator=generator).to(device)
        rows = dy[:, None] + torch.arange(h, device=device)
        cols = dx[:, None] + torch.arange(w, device=device)
        x = padded[torch.arange(b, device=device)[:, None, None, None],
                   torch.arange(c, device=device)[None, :, None, None],
                   rows[:, None, :, None], cols[:, None, None, :]]
    if flip:
        flip_mask = (torch.rand(b, generator=generator) < 0.5).to(device)
        x = torch.where(flip_mask[:, None, None, None], x.flip(3), x)
    return x
