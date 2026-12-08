"""Mark the grouped wgrad GEMM that computes the selected Qwen FC2 parameter."""

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import wraps
from unittest.mock import patch


class FC2WeightGradient:
    def __init__(self, model, evidence, operands, mark):
        from transformer_engine.pytorch.module import grouped_linear

        example = evidence['example']
        chunk, path = example['layer'].split('.', 1)
        if chunk != '0':
            raise ValueError('This observation requires the single local model chunk')
        bucket, = (b for b in evidence['bucket_evidence'] if b['buffer'] == 'expert' and b['bucket'] == 0)
        layer = f'{path}.experts.linear_fc2'
        fc2 = model.get_submodule(layer)
        self.parameters = operands['parameters']
        weights = fc2._get_weight_tensors()
        if (operands['rank'], operands['step'], operands['microbatch'], operands['group_ordinal'],
                operands['source_sha256']) != (evidence['rank'], evidence['step'], example['microbatch'],
                example['exact_matching_EP_group_ordinals'][0], evidence['source_digests']):
            raise ValueError('Gradient operands and exchange evidence belong to different observations')
        for name, row in self.parameters.items():
            if (name != f"{layer}.weight{row['slot']}" or name not in bucket['parameters']
                    or weights[row['slot']] is not model.get_parameter(name)):
                raise ValueError('TE weight slot is not the named member of the original bucket')
        self.store = fc2.wgrad_store
        self.te = grouped_linear
        self.mark = mark
        self.active = ContextVar('fc2_native_backward', default=None)
        self.result = dict(layer=layer, gemm_calls=[])
        self.read_operands = None
        self.label = f"qwen:wgrad:{evidence['rank']}:{evidence['step']}:{example['microbatch']}:{layer}"

    def _retain_dy(self, name, dy):
        if name == 'general_grouped_gemm':
            tensors = {key: dy[row['slot']].detach() for key, row in self.parameters.items()}
            return lambda: tensors
        # TE's BF16 grouped path stores element offsets and row counts on the device.
        # Keep references now; reading offsets and bytes inside the NVTX range would synchronize.
        data, sizes, offsets = dy.rowwise_data.detach(), dy.first_dims.detach(), dy.tensor_offsets.detach()
        width = dy.logical_shape[1]
        def unpack():
            lengths, starts = sizes.tolist(), offsets.tolist()
            return {key: data.narrow(0, starts[i], lengths[i] * width).view(lengths[i], width)
                    for key, row in self.parameters.items() for i in (row['slot'],)}
        return unpack

    @contextmanager
    def _active_call(self, backend, deferred):
        token = self.active.set((backend, deferred))
        try:
            yield
        finally:
            self.active.reset(token)

    @contextmanager
    def step(self):
        def observe(name):
            gemm = getattr(self.te, name)

            @wraps(gemm)
            def call(*args, **kwargs):
                state = self.active.get()
                if state is None or name != state[0] or kwargs.get('layout') != 'NT':
                    return gemm(*args, **kwargs)
                if name == 'general_grouped_gemm' and not kwargs['grad']:
                    raise ValueError('The selected NT call is not a TE split-weight gradient')
                with self.mark(self.label):
                    output = gemm(*args, **kwargs)
                self.read_operands = self._retain_dy(name, args[1])
                self.result['gemm_calls'].append(dict(backend=name, deferred=state[1]))
                return output
            return patch.object(self.te, name, call)

        with ExitStack() as patches:
            for name in ('general_grouped_gemm', 'general_grouped_gemm_for_grouped_tensor'):
                patches.enter_context(observe(name))
            yield self
        if len(self.result['gemm_calls']) != 1:
            raise ValueError('Expected exactly one grouped FC2 wgrad invocation within this step')

        from audit_old_dense_work import tensor_identity
        self.result['grad_output'] = {}
        for key, tensor in self.read_operands().items():
            actual = tensor_identity(tensor)
            expected = self.parameters[key]
            if any(actual[k] != expected[k] for k in ('shape', 'dtype', 'raw_sha256')):
                raise ValueError(f'Actual wgrad input for {key} differs from the native operand')
            self.result['grad_output'][key] = actual
        self.read_operands = None

    @contextmanager
    def selected_backward(self):
        backward = self.te._GroupedLinear.backward
        put = self.store.put

        @wraps(backward)
        def dispatch(ctx, *args):
            if ctx.wgrad_store is not self.store:
                return backward(ctx, *args)
            backend = ('general_grouped_gemm_for_grouped_tensor' if ctx.grouped_tensor_supported
                       else 'general_grouped_gemm')

            def enqueue(tensors, compute):
                def execute(*operands):
                    with self._active_call(backend, True):
                        return compute(*operands)
                return put(tensors, execute)

            with self._active_call(backend, False), patch.object(self.store, 'put', enqueue):
                return backward(ctx, *args)

        with patch.object(self.te._GroupedLinear, 'backward', staticmethod(dispatch)):
            yield
