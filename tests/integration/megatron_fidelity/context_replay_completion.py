"""Publish completed replay inventories only after the wire runtime consumes every endpoint."""

from context_operand_runtime import ContextOperands


class ReplayOperands(ContextOperands):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.completed_steps = []

    def begin(self, group):
        super().begin(group)
        self._inventory_size = len(self.native)

    def end(self):
        ordinal = self.ordinal
        super().end()
        self.completed_steps.append(dict(ordinal=ordinal, endpoints_consumed=self._inventory_size,
                                         inventory_sha256=self.manifest['ranks'][self.rank]['steps'][ordinal]))
