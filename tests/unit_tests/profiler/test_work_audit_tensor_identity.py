"""Keep raw storage identity and signed-zero normalization for audit tensors."""

import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch


PATH = Path(__file__).resolve().parents[3] / "tests/integration/megatron_fidelity/audit_old_dense_work.py"
SPEC = importlib.util.spec_from_file_location("work_audit", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_tensor_identity_supports_raw_storage_and_signed_zero(dtype):
    positive = torch.tensor([0.0, 1.0, -2.0], dtype=dtype)
    negative = torch.tensor([-0.0, 1.0, -2.0], dtype=dtype)
    first, second = MODULE.tensor_identity(positive), MODULE.tensor_identity(negative)
    raw = positive.reshape(-1).view(torch.uint8).numpy().tobytes()
    assert first["shape"] == [3] and first["dtype"] == str(dtype)
    assert first["raw_sha256"] == hashlib.sha256(raw).hexdigest()
    assert first["sha256"] == second["sha256"]
    assert first["raw_sha256"] != second["raw_sha256"]


def test_scalar_and_noncontiguous_bfloat16_keep_original_shape():
    scalar = torch.tensor(2.0, dtype=torch.bfloat16)
    values = torch.arange(12, dtype=torch.bfloat16).view(3, 4).t()
    assert MODULE.tensor_identity(scalar)["shape"] == []
    assert MODULE.tensor_identity(values)["shape"] == [4, 3]
    assert MODULE.tensor_identity(values) == MODULE.tensor_identity(values.contiguous())


def test_integer_identity_matches_existing_numpy_bytes():
    values = torch.tensor([2, -3, 0], dtype=torch.long)
    identity = MODULE.tensor_identity(values)
    expected = hashlib.sha256(values.numpy().tobytes()).hexdigest()
    assert identity["sha256"] == identity["raw_sha256"] == expected


# Frozen value oracle from c912037.
def tensor_identity(tensor, scale=None):
    """Compare finite values while preserving the original storage fingerprint."""
    if tensor is None:
        return None
    import torch

    cpu = tensor.detach().contiguous().cpu()
    if scale is not None:
        cpu = cpu * scale
    raw_bytes = cpu.reshape(-1).view(torch.uint8).numpy().tobytes()
    raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    if cpu.is_floating_point():
        cpu = cpu.clone()
        cpu[cpu == 0] = 0
    normalized_bytes = cpu.reshape(-1).view(torch.uint8).numpy().tobytes()
    return {"shape": list(cpu.shape), "dtype": str(cpu.dtype),
            "sha256": hashlib.sha256(normalized_bytes).hexdigest(),
            "raw_sha256": raw_sha256}


@pytest.mark.parametrize('dtype,one,inf', [
    (torch.float16, 0x3c00, 0x7c00), (torch.bfloat16, 0x3f80, 0x7f80),
    (torch.float32, 0x3f800000, 0x7f800000), (torch.float64, 0x3ff0000000000000, 0x7ff0000000000000)])
def test_float_bit_patterns_against_entry(dtype, one, inf):
    width = dtype.itemsize
    sign = 1 << (8 * width - 1)
    patterns = np.array([0, sign, one, sign | one, inf, sign | inf, 1, sign | 1,
                         inf + 1, inf + 2, sign | (inf + 3), sign | (inf + 4)], dtype=f'u{width}')
    bits = torch.from_numpy(patterns.copy()).view(dtype)
    for x in (bits, bits[:1], bits[1:2], bits[:0], bits[1], bits.view(3, 4).T, bits[1::2]):
        for scale in (None, -0.5):
            assert MODULE.tensor_identity(x, scale) == tensor_identity(x, scale)
    np.testing.assert_array_equal(bits.view(torch.uint8).numpy(), patterns.view(np.uint8))


@pytest.mark.parametrize('value', [None, torch.tensor(False), torch.tensor([1, 2]),
                                   torch.tensor([-0.+1j, complex(-0., -0.)])])
def test_other_values_against_entry(value):
    assert MODULE.tensor_identity(value) == tensor_identity(value)


def test_snapshot_finishes_shared_views_and_late_signed_zeros_in_order():
    x = torch.arange(4_000_000, dtype=torch.float32)
    x[1_500_000] = x[-1] = -0.
    values = [x, x[::2], x[1::2], x[:3], x]
    expected = [tensor_identity(t) for t in values]
    actual = MODULE.tensor_identities(values)
    assert [tensor_identity(t) for t in values] == expected
    x.fill_(1)
    assert actual == expected


def test_target_checkpoint_preserves_order_and_numpy_values(monkeypatch):
    # This caller uses the pinned Megatron-Core 0.20 training imports.
    pytest.importorskip('megatron.core.hyper_comm_grid')
    monkeypatch.syspath_prepend(str(PATH.parent))
    from target_work_audit import state_identities

    x = torch.arange(400_000, dtype=torch.float32)
    x[-1] = -0.
    array = x.numpy()[::-1]
    array.flags.writeable = False
    checkpoint = {8: (x, {3: array, 1: np.int64(-7)}), 2: [None, x[::2], np.array(-0.)]}
    expected = {8: [tensor_identity(x), {3: tensor_identity(torch.from_numpy(array.copy())), 1: -7}],
                2: [None, tensor_identity(x[::2]), tensor_identity(torch.tensor(-0., dtype=torch.float64))]}
    actual = state_identities(checkpoint)
    assert list(actual) == [8, 2] and list(actual[8][1]) == [3, 1]
    assert actual == expected
