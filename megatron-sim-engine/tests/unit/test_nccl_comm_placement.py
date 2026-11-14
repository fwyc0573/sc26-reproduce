"""Verify communication table selection uses configured rank placement."""

import unittest
from unittest.mock import patch

from src.core.comm_sim import nccl_comm


class TestCommunicationPlacement(unittest.TestCase):
    def test_same_node_collectives_use_intra_node_table(self):
        for local_size, members in ((4, [0, 2]), (8, [4, 6]), (8, [8, 10])):
            with self.subTest(local_size=local_size, members=members), patch.object(nccl_comm, "GPUS_PER_MACHINE", local_size):
                for operation in ("allreduce", "allgather", "reduce_scatter", "all_to_all", "send_recv"):
                    table, _ = nccl_comm.get_across_comm_type_and_comm_func(members, operation)
                    self.assertEqual(table, nccl_comm.INTRA_COMM)

    def test_cross_node_collectives_retain_mixed_table(self):
        with patch.object(nccl_comm, "GPUS_PER_MACHINE", 4):
            for members in ([0, 4], [3, 4], list(range(8))):
                with self.subTest(members=members):
                    table, _ = nccl_comm.get_across_comm_type_and_comm_func(members, "allreduce")
                    self.assertEqual(table, nccl_comm.MIXED_COMM)

    def test_placement_change_invalidates_cached_prediction(self):
        with patch.object(nccl_comm, "GPUS_PER_MACHINE", 8), patch.dict(nccl_comm._comm_time_cache, clear=True):
            before = nccl_comm.get_comm_op_exc_time([0, 4], 6881411072, "allreduce")
            self.assertEqual(before, 42.25)
            nccl_comm.set_gpus_per_machine(4)
            self.assertFalse(nccl_comm._comm_time_cache)
            after = nccl_comm.get_comm_op_exc_time([0, 4], 6881411072, "allreduce")
            self.assertEqual(after, 62.2)


if __name__ == "__main__":
    unittest.main()
