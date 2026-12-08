"""Verify the selected TE wgrad range against CPU products and the real deferred queue."""

import argparse
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from observe_qwen_fc2_wgrad import FC2WeightGradient


def exercise(evidence, operands, dy, grouped, delayed):
    import torch
    from transformer_engine.pytorch.module import grouped_linear as te
    from transformer_engine.pytorch.module._common import WeightGradStore

    example = evidence['example']
    n = 16
    fc2 = torch.nn.Module()
    weights = [torch.nn.Parameter(torch.ones(dy.shape[1], 2, dtype=dy.dtype)) for _ in range(n)]
    for i, w in enumerate(weights):
        fc2.register_parameter(f'weight{i}', w)
    fc2._get_weight_tensors = lambda: weights
    fc2.wgrad_store = WeightGradStore(delay_wgrad_compute=delayed)
    model = torch.nn.Module()
    path = example['layer'].split('.', 1)[1] + '.experts.linear_fc2'
    parent = model
    *parents, leaf = path.split('.')
    for component in parents:
        child = torch.nn.Module()
        parent.add_module(component, child)
        parent = child
    parent.add_module(leaf, fc2)
    counts = operands['total_counts']
    width = dy.shape[1]
    x = torch.arange(sum(counts) * 2, dtype=torch.float32).reshape(-1, 2).remainder(7).to(dy.dtype)
    expected = [b.float().T @ a.float() for a, b in zip(x.split(counts), dy.split(counts), strict=True)]
    frames, labels = [], []

    @contextmanager
    def mark(label):
        frames.append(label)
        labels.append(label)
        try:
            yield
        finally:
            assert frames.pop() == label

    def ctx(store):
        inputs = list(x.clone().split(counts))
        splits = torch.tensor(counts)
        offsets = te.GroupedTensorStorage.make_tensor_offsets(splits, width)
        saved = ([x.clone(), *weights, splits, None, None, offsets] if grouped
                 else [*inputs, *weights, *weights, *([None] * n)])
        tensors, objects = te.prepare_for_saving(*saved)
        return SimpleNamespace(saved_tensors=tensors, tensor_objects=objects,
            grouped_tensor_supported=grouped, num_gemms=n, single_grouped_weight=False,
            single_grouped_bias=False, weights_requires_grad=True, fuse_wgrad_accumulation=False,
            requires_dgrad=False, fp8=False, debug=False, cpu_offloading=False, use_bias=False,
            reduce_and_update_bwd_fp8_tensors=False, save_original_input=False, backward_override=None,
            activation_dtype=x.dtype, grad_output_quantizers=[None]*n, grad_weight_quantizers=[None]*n,
            is_first_microbatch=None, device=x.device, weights_shape_0=width, weights_shape_1=2,
            m_splits=counts, wgrad_store=store)

    entries = []
    def gemm(a, b, out, **kwargs):
        assert kwargs['layout'] == 'NT'
        entries.append(bool(frames))
        if isinstance(b, te.GroupedTensorStorage):
            b = b.rowwise_data.reshape(-1, width).split(counts)
        for a_i, b_i, dst in zip(a, b, out, strict=True):
            dst.copy_(b_i.float().T @ a_i.float())
        return out, [None] * len(out), None

    with ExitStack() as backend:
        from transformer_engine.pytorch import utils
        backend.enter_context(patch.object(utils, '_empty_tensor', lambda: torch.empty(0)))
        backend.enter_context(patch.object(te, 'general_grouped_gemm', gemm))
        backend.enter_context(patch.object(te, 'general_grouped_gemm_for_grouped_tensor', gemm))
        # Supply the CPU representation of a saved grouped input; the actual TE backward
        # still selects the backend and either calls or queues its real wgrad callback.
        restore = te.restore_from_func_ctx
        def restore_cpu(c):
            values = list(restore(c))
            if c.grouped_tensor_supported:
                values[0] = values[0].split(counts)
            return values
        backend.enter_context(patch.object(te, 'restore_from_func_ctx', restore_cpu))
        original = te._GroupedLinear.backward
        observer = FC2WeightGradient(model, evidence, operands, mark)
        with observer.step():
            with observer.selected_backward():
                # The other layer has identical shapes and uses the same TE dispatch.
                te._GroupedLinear.backward(ctx(WeightGradStore()), dy, None)
                grads = te._GroupedLinear.backward(ctx(fc2.wgrad_store), dy, None)[5:5+n]
            assert te._GroupedLinear.backward is original
            if delayed:
                assert not labels and entries == [False]
                (_, _, _), tensors = fc2.wgrad_store.pop()
                assert all(g is other for g, other in zip(grads, tensors[2], strict=True))
        assert te._GroupedLinear.backward is original
    assert entries == [False, True] and len(labels) == 1 and not frames
    assert all(torch.equal(g, e.to(g.dtype)) for g, e in zip(grads, expected, strict=True))
    call, = observer.result['gemm_calls']
    assert call['deferred'] is delayed
    return dict(call, actual_wgrad_operands=observer.result['grad_output'], marked_gemm_calls=1,
                unmarked_other_layer=1, gradients_exact=len(grads), expert15_rows=counts[-1])


if __name__ == '__main__':
    import torch
    import transformer_engine
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bucket-evidence', type=Path, required=True)
    parser.add_argument('--fc2-operands', type=Path, required=True)
    parser.add_argument('--collective', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    evidence = json.loads(args.bucket_evidence.read_bytes())
    from audit_old_dense_work import tensor_identity
    from hashlib import sha256
    witness = json.loads(args.fc2_operands.read_bytes())
    assert sha256(args.collective.read_bytes()).hexdigest() == witness['collective_file_sha256']
    rec = torch.load(args.collective, weights_only=True, map_location='cpu')
    first, second = rec['output'].split(rec['output_splits'])
    local = witness['rank0_rows']
    remote = [n - m for n, m in zip(witness['total_counts'], local, strict=True)]
    dy = torch.cat([torch.cat(pair) for pair in zip(first.split(local), second.split(remote), strict=True)])
    assert tensor_identity(dy)['raw_sha256'] == evidence['example']['retained_storages']['expert_output_gradient']['sha256']
    result = {'cases': [exercise(evidence, witness, dy, g, d) for g in (False, True) for d in (False, True)],
              'torch': torch.__version__, 'transformer_engine': transformer_engine.__version__,
              'scope': 'Real TE backward dispatch and WeightGradStore; native BF16 output gradients, CPU input matrices, '
                       'and CPU matrix multiply. No CUDA launch or completion is inferred.'}
    with args.output.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
