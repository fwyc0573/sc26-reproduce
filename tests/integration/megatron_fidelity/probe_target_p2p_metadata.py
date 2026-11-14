"""Exercise native batched P2P metadata without issuing physical communication."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-source", type=Path, required=True)
    parser.add_argument("--temporary-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    sys.path.insert(0, str(options.target_source.resolve()))
    import torch
    import torch.distributed as distributed
    from megatron.core.pipeline_parallel.p2p_communication import _batched_p2p_ops

    source = Path(__file__).resolve().parents[3] / "megatron/profiler/core020_process_groups.py"
    spec = importlib.util.spec_from_file_location("logical_groups", source)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    options.temporary_directory.mkdir(parents=True, exist_ok=True)
    observations = []
    original_internal_rank = distributed.distributed_c10d.get_group_rank
    original_internal_global_rank = distributed.distributed_c10d.get_global_rank
    with tempfile.TemporaryDirectory(dir=options.temporary_directory) as scratch:
        distributed.init_process_group("gloo", init_method=Path(scratch, "rendezvous").as_uri(),
                                       rank=0, world_size=1)
        try:
            for rank in range(4):
                with adapter.logical_model_parallel(rank, 4, 1, 2, 1) as collection:
                    members = list(collection.pp.members)
                    peer = members[1 - collection.pp.rank()]
                    tensors = {name: torch.full((2,), index, dtype=torch.float32)
                               for index, name in enumerate(("send_next", "recv_prev", "send_prev", "recv_next"))}
                    transfers = []
                    requests = [object() for _ in tensors]

                    def capture_batch(ops):
                        assert all(isinstance(op, distributed.P2POp) for op in ops)
                        for op in ops:
                            direction = next(name for name, tensor in tensors.items() if op.tensor is tensor)
                            assert op.group is collection.pp
                            assert op.peer == peer and op.group_peer == 1 - collection.pp.rank()
                            expected = distributed.isend if direction.startswith("send") else distributed.irecv
                            assert op.op is expected
                            transfers.append({"direction": direction, "peer": op.peer,
                                              "group_peer": op.group_peer, "group_members": members,
                                              "shape": list(op.tensor.shape), "dtype": str(op.tensor.dtype)})
                        return requests

                    with patch.object(distributed, "batch_isend_irecv", capture_batch):
                        result = _batched_p2p_ops(
                            tensor_send_prev=tensors["send_prev"], tensor_recv_prev=tensors["recv_prev"],
                            tensor_send_next=tensors["send_next"], tensor_recv_next=tensors["recv_next"],
                            group=collection.pp, prev_pipeline_rank=peer, next_pipeline_rank=peer)
                    local_peer = distributed.P2POp(distributed.isend, tensors["send_next"],
                        group=collection.pp, group_peer=1 - collection.pp.rank())
                    assert local_peer.peer == peer and local_peer.group_peer == 1 - collection.pp.rank()
                    assert result is requests
                    assert [row["direction"] for row in transfers] == list(tensors)
                    assert distributed.distributed_c10d.get_group_rank(distributed.group.WORLD, 0) == 0
                    assert distributed.distributed_c10d.get_global_rank(distributed.group.WORLD, 0) == 0
                    observations.append({"rank": rank, "transfers": transfers})
                assert distributed.distributed_c10d.get_group_rank is original_internal_rank
                assert distributed.distributed_c10d.get_global_rank is original_internal_global_rank
                assert distributed.get_rank() == 0 and distributed.get_world_size() == 1
        finally:
            distributed.destroy_process_group()
    paths = [source, Path(__file__), options.target_source / "megatron/core/pipeline_parallel/p2p_communication.py"]
    report = {"passed": True, "execution_completed": True, "python": sys.version, "torch": torch.__version__,
              "observations": observations, "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
              "scope": "Native Torch P2POp construction, peer ranks and batched message ordering. Physical transport is intercepted; remote operands, GPU kernels and timing remain unqualified."}
    with options.output.open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    print("TARGET_BATCHED_P2P_METADATA_PASS", len(observations), flush=True)


if __name__ == "__main__":
    main()
