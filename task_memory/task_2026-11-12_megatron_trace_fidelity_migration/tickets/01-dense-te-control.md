# 01: Dense Transformer Engine control at CP1

**What to build:** a registered dense case that trains through Transformer Engine attention instead of
the local implementation, at one context-parallel rank, and goes the whole way through native capture,
trace, simulator replay and comparison. Context parallelism is unreachable without Transformer
Engine, so every later ticket's error is only attributable if a Transformer Engine case at the same
shape has already been measured on its own.

The case is dense, BF16, causal, one tensor-parallel rank, two pipeline stages, one expert-parallel
rank, one data-parallel rank, no sequence parallelism, no distributed optimizer and no gradient
overlap. The case registry gains a context-parallel dimension, set to one here, with existing cases
keeping their current behaviour and their current evidence paths untouched.

This ticket also answers a question that decides whether later tickets can pass at all. The two
registered Transformer Engine cases today report raw numerical failures concentrated on the first
pipeline stage, diagnosed as multi-rank peer-wait overlap compressing native active time against an
uncoupled single-GPU replay. Whether a dense Transformer Engine case at one tensor-parallel rank
reproduces that failure mode is unknown and is worth knowing before spending a context-parallel
implementation on it.

**Blocked by:** None (can start immediately).

**Status:** ready-for-agent

- [ ] The case is registered with its own name, its own evidence paths and a context-parallel
      dimension of one; no existing case's configuration, evidence identity, coarse operation counts
      or published results change.
- [ ] Native capture runs on its own fresh evidence and the resolved configuration is read back from
      the run rather than assumed: Transformer Engine attention actually selected, sequence
      parallelism actually off, one context-parallel rank.
- [ ] The trace replays through the formal simulator entry point and the step simulates to
      completion, with the pipeline payload bytes matching between native send, native receive and
      the simulator.
- [ ] The matched per-rank numerical report is published for every rank and repetition under the
      established protocol, with absolute and relative errors and untrimmed samples. A failure is an
      acceptable outcome; an undiagnosed failure is not. If the first-stage peer-wait failure mode
      appears here too, the report states that and says what it implies for the later tickets.
- [ ] The report states plainly whether this case is a passing control or a measured-and-diagnosed
      one, so later tickets cite it correctly.
