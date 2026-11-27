"""Chunked diagnostics for same-layout real tensors; the reference is the relative-error denominator."""
import math

import torch


# A native gradient bucket can contain billions of elements. Bound the widened arithmetic
# and mismatch indices to one block, independent of model size.
_BLOCK = 1 << 20


def _number(value):
    # Keep nonfinite measurements explicit and portable in strict JSON reports.
    return value if math.isfinite(value) else str(value)


def tensor_difference(actual, reference, *, bitwise):
    """Compare CPU snapshots. Numeric mode matches torch.equal (NaNs differ, signed zeros agree).

    Bitwise mode counts elements with different storage bits. An error over reference zero
    is infinite for a nonzero difference and zero for a sign-only difference. NaN propagates
    to the corresponding maximum when the numerical distance is undefined.
    """
    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        raise ValueError('Difference statistics require matching shapes and dtypes')
    if actual.device.type != 'cpu' or reference.device.type != 'cpu':
        raise ValueError('Difference statistics require CPU snapshots')
    r = reference.detach().reshape(-1)
    return chunk_difference(actual, lambda start, stop: r[start:stop], bitwise=bitwise)


def chunk_difference(actual, reference_block, *, bitwise=False):
    a = actual.detach().reshape(-1)
    word = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    count, example = 0, None
    abs_max, rel_max = 0., 0.
    for start in range(0, a.numel(), _BLOCK):
        x, y = a[start:start + _BLOCK], reference_block(start, start + _BLOCK)
        unequal = x.view(word) != y.view(word) if bitwise else x != y
        n = int(unequal.sum())
        if not n:
            continue
        count += n
        if example is None:
            offset = int(unequal.to(torch.uint8).argmax())
            index = torch.unravel_index(torch.tensor(start + offset), actual.shape)
            example = dict(index=[int(i) for i in index], actual=_number(x[offset].item()),
                           reference=_number(y[offset].item()))
        x, y = x[unequal].double(), y[unequal].double()
        absolute = (x - y).abs()
        relative = torch.where(absolute == 0, 0., absolute / y.abs())
        ab, rel = absolute.max().item(), relative.max().item()
        abs_max = ab if math.isnan(ab) else max(abs_max, ab)
        rel_max = rel if math.isnan(rel) else max(rel_max, rel)
    return dict(shape=list(actual.shape), dtype=str(actual.dtype), elements=a.numel(),
                differing_elements=count, max_abs=_number(abs_max), max_rel=_number(rel_max), example=example)
