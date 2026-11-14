"""Observe native target MoE module boundaries without replacing token dispatch."""

from contextlib import contextmanager

from audit_old_dense_work import tensor_identity


@contextmanager
def observe_target_moe_work(model, current_step, snapshots):
    """Retain routing, expert operands and gradients in the existing snapshot format.

    Tensor copies belong to diagnostic work audits. They must not enter formal
    coarse compute measurements. Native router, dispatcher and expert execution
    remains unchanged throughout this observer's lifetime.
    """
    from megatron.core.transformer.moe.moe_layer import MoELayer

    handles = []

    def retain(record, name, tensor):
        record[name] = tensor.detach().cpu().clone()
        if tensor.requires_grad:
            def gradient(value):
                record[name + "_gradient"] = value.detach().cpu().clone()
            handles.append(tensor.register_hook(gradient))

    def install(layer, name):
        active = None
        snapshot = None

        def begin(module, inputs):
            nonlocal active, snapshot
            step = current_step()
            if step is None:
                active = snapshot = None
                return
            active = {"layer": name, "microbatch": step["forward_count"] - 1,
                "input": tensor_identity(inputs[0]),
                "local_expert_indices": list(module.local_expert_indices), "fixed_routing": False}
            snapshot = {"layer": name, "microbatch": active["microbatch"]}
            step.setdefault("moe", []).append(active)
            snapshots.append(snapshot)
            retain(snapshot, "input", inputs[0])

        def routing(module, inputs, output):
            if active is not None:
                scores, indices = output
                active.update(routing_scores=tensor_identity(scores), routing_indices=tensor_identity(indices))
                retain(snapshot, "routing_scores", scores)
                snapshot["routing_indices"] = indices.detach().cpu().clone()

        def experts_begin(module, inputs):
            if active is not None:
                dispatched, counts = inputs[:2]
                active.update(dispatched_input=tensor_identity(dispatched), tokens_per_expert=counts.tolist())
                retain(snapshot, "dispatched_input", dispatched)
                snapshot["tokens_per_expert"] = counts.detach().cpu().clone()

        def experts_end(module, inputs, output):
            if active is not None:
                active["expert_output"] = tensor_identity(output[0])
                retain(snapshot, "expert_output", output[0])

        def end(module, inputs, output):
            if active is not None:
                active["output"] = tensor_identity(output[0])
                retain(snapshot, "output", output[0])

        handles.extend((layer.register_forward_pre_hook(begin), layer.register_forward_hook(end),
            layer.router.register_forward_hook(routing), layer.experts.register_forward_pre_hook(experts_begin),
            layer.experts.register_forward_hook(experts_end)))

    try:
        for index, chunk in enumerate(model):
            for name, layer in chunk.named_modules():
                if isinstance(layer, MoELayer):
                    install(layer, f"{index}.{name}")
        yield
    finally:
        for handle in reversed(handles):
            handle.remove()
