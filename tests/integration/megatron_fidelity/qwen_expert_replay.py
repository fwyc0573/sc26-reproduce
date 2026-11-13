"""Reconstruct actual TP1 expert exchange operands from retained native MoE tensors."""

from pathlib import Path


EXCHANGES = ("forward_dispatch", "forward_combine", "backward_combine", "backward_dispatch")


def restore_order(tensor, indices):
    import torch

    result = torch.empty_like(tensor)
    result.index_copy_(0, indices, tensor)
    return result


def receive(sends, splits, members, rank):
    """Assemble sender blocks in the ordering used by native all_to_all_single."""
    import torch

    receiver = members.index(rank)
    return torch.cat([sends[peer].narrow(0, sum(splits[peer][:receiver]), splits[peer][receiver])
                      for peer in members])


def native_exchanges(records, members, expert_indices):
    """Derive sends, including gradients, without using a native received result."""
    import torch

    if len(members) != 2 or set(records) != set(members) or set(expert_indices) != set(members):
        raise ValueError("Qwen expert receive replay requires the measured TP1 EP2 pair")
    orders, sender_splits, receiver_splits, expert_orders = {}, {}, {}, {}
    counts = {}
    for rank in members:
        indices = records[rank]["routing_indices"]
        orders[rank] = torch.argsort(indices.flatten(), stable=True)
        counts[rank] = {expert: int((indices == expert).sum())
                        for experts in expert_indices.values() for expert in experts}
        sender_splits[rank] = [sum(counts[rank][expert] for expert in expert_indices[peer])
                               for peer in members]
    for rank in members:
        receiver_splits[rank] = [sender_splits[peer][members.index(rank)] for peer in members]
        labels = torch.cat([torch.repeat_interleave(torch.arange(len(expert_indices[rank])),
                            torch.tensor([counts[peer][expert] for expert in expert_indices[rank]]))
                            for peer in members])
        expert_orders[rank] = torch.argsort(labels, stable=True)
    sends = {name: {} for name in EXCHANGES}
    for rank in members:
        row = records[rank]
        topk = row["routing_indices"].shape[1]
        tokens = orders[rank] // topk
        sends["forward_dispatch"][rank] = row["input"].reshape(-1, row["input"].shape[-1])[tokens]
        sends["forward_combine"][rank] = restore_order(row["expert_output"], expert_orders[rank])
        output_gradient = row["output_gradient"].reshape(-1, row["output_gradient"].shape[-1])
        scores = row["routing_scores"].flatten()[orders[rank]]
        sends["backward_combine"][rank] = output_gradient[tokens] * scores.unsqueeze(-1)
        sends["backward_dispatch"][rank] = restore_order(row["dispatched_input_gradient"], expert_orders[rank])
    return {rank: {name: {
        "input": sends[name][rank],
        "input_splits": (sender_splits if name in ("forward_dispatch", "backward_combine")
                         else receiver_splits)[rank],
        "output_splits": (receiver_splits if name in ("forward_dispatch", "backward_combine")
                          else sender_splits)[rank],
        "peer_input": sends[name][next(peer for peer in members if peer != rank)],
        "peer_input_splits": (sender_splits if name in ("forward_dispatch", "backward_combine")
                              else receiver_splits)[next(peer for peer in members if peer != rank)],
        "output": receive(sends[name], sender_splits if name in ("forward_dispatch", "backward_combine")
                          else receiver_splits, members, rank),
        "expert_order": expert_orders[rank], "token_order": orders[rank],
    } for name in EXCHANGES} for rank in members}


def validate_native_exchanges(records, exchanges):
    """Check independent sender assemblies against actual forward and backward boundaries."""
    checks = []
    for rank, flows in exchanges.items():
        row = records[rank]
        dispatch = flows["forward_dispatch"]
        combine = flows["forward_combine"]
        gradient = flows["backward_combine"]
        merged = restore_order(combine["output"], combine["token_order"])
        merged = merged.reshape(*row["routing_scores"].shape, merged.shape[-1])
        merged = (merged * row["routing_scores"].unsqueeze(-1)).sum(dim=1).reshape(row["output"].shape)
        checks.append({"rank": rank,
                       "dispatch_exact": bool((dispatch["output"][dispatch["expert_order"]] == row["dispatched_input"]).all()),
                       "combine_exact": bool((merged == row["output"]).all()),
                       "combine_gradient_exact": bool((gradient["output"][gradient["expert_order"]] == row["expert_output_gradient"]).all())})
    return checks


def load_native_pair(audits, members, step):
    """Read the existing snapshots only after checking their recorded identities and sizes."""
    import torch

    from audit_old_dense_work import tensor_identity
    from compare_dense_work_audits import identity

    records, experts = {}, {}
    for rank in members:
        audit = audits[rank]
        saved = audit["steps"][step]
        receipt = saved["native_moe_snapshot"]
        path = Path(receipt["path"]).resolve()
        path.relative_to(Path("/mnt/codesign-exp/ycfeng"))
        if path.stat().st_size != receipt["bytes"]:
            raise ValueError("Native MoE snapshot size changed: " + str(path))
        snapshot = torch.load(path, map_location="cpu", weights_only=True)
        if snapshot["rank"] != rank or snapshot["step"] != step:
            raise ValueError("Native MoE snapshot rank/step differs from its audit")
        records[rank] = {(row["layer"], row["microbatch"]): row for row in snapshot["records"]}
        expected = {(row["layer"], row["microbatch"]): row for row in saved["moe"]}
        if len(records[rank]) != len(snapshot["records"]) or records[rank].keys() != expected.keys():
            raise ValueError("Native MoE snapshot repeats or omits a boundary")
        experts[rank] = {}
        for key, row in records[rank].items():
            for name in ("input", "routing_indices", "routing_scores", "dispatched_input", "expert_output", "output"):
                if identity(tensor_identity(row[name])) != identity(expected[key][name]):
                    raise ValueError("Native MoE snapshot changed: " + str((rank, step, key, name)))
            experts[rank][key] = expected[key]["local_expert_indices"]
    return records, experts
