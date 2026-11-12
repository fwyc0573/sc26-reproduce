# Megatron End-to-End Simulation

This project models distributed training from captured rank workloads and communication behavior.

## Language

**Fake mode**:
A capture mode in which a physical GPU represents a rank in a larger logical training topology while communication is represented without executing that topology's full distributed exchange.
_Avoid_: Real distributed execution.

**Representative rank**:
A logical training rank selected to characterize work shared by ranks with equivalent roles in the simulated topology.
_Avoid_: Physical GPU, complete rank coverage.

**Recorded communication**:
A description of a communication operation and its participants, tensor properties, and ordering, independent of whether the distributed exchange physically executes during capture.
_Avoid_: Measured communication latency.

**Overlap slowdown**:
The change in computation duration caused by concurrent communication during a training interval.
_Avoid_: Communication latency, total step-time error.

**Simulated step time**:
The elapsed time predicted for one training step after computation, communication, and their dependencies are scheduled together.
_Avoid_: Sum of compute durations, simulator runtime.

**Actual compute time**:
The time spent on computation by the corresponding rank in real distributed training under the matched workload and stated overlap conditions. Communication, waits, and total step elapsed time are distinct quantities.
_Avoid_: Fake process runtime, end-to-end step time.
