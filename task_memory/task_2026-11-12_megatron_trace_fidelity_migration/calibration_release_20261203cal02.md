# Calibration 20261203cal02 release and publication

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-03 | Lead accepted acquisition/source release and publication of the independently reviewed negative measurement; archived derived evidence durably without changing the original capture. |

## Lead disposition

Acquisition/release is verified; the measurement is accepted **as a negative result only**. Independent review `678df65d` returned `no_findings` and reproduced native output byte-for-byte. No clock-v2 ceiling, Criterion7 pass, lane policy, spending approval or formal store is accepted.

The exact job `exp-1203-190149-672917` is Succeeded under personal creator `i-fengyicheng`, codesign-default/nonpreemptible, one8H800/64CPU/250GiB replica, the registered image and local NFS. Container ran11:06:09Z–11:08:30Z, exit0/no restarts on gpu-h800-0526; launcher exited0 at11:08:35Z. The lead's independent11:23:02Z API check, absent owner processes and all1,845 unchanged hashes establish release. The prior20261202cal01 failure remains unchanged.

Native extraction retains48/48slots and96/96endpoints. All16 matched triples refuse at the original1000ns budget;37/96 mixed bounds exceed even the provisional250000ns by arithmetic comparison. The maximum25529564ns is a conservative uncertainty allowance, not an observed absolute clock displacement. See the full measurement report and review for bracket arithmetic and limits.

## Durable evidence locations

Original native capture remains unchanged, with42 authenticated files:

```text
/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_te_cp2_s4096_pp4_det_late_peer_20261203cal02
```

Derived analysis/review is archived separately, with56 files independently hash-checked against local originals:

```text
/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_te_cp2_s4096_pp4_det_late_peer_analysis_20261203cal02
```

The archive includes `analysis/`, `review/`, `platform_verified.json`, `calibration_launcher_exit.json` and the original `archive.remote.sha256`. File checksums, relative to that derived directory, are retained locally as `calibration_analysis_archive_20261203cal02.sha256` in this task directory. The SSH mount spelling is `/mnt/ws-jfs/ycfeng`, not a different storage namespace.

The14,505,824-byte witness remains under derived `analysis/target_dense_te_cp2_s4096_pp4_det_late_peer_witness_20261203cal02.json`, SHA256`d3fe0cd08d2e5bbb19c622887589407d850894f48c3a448534aae9f349bcd9c6`. The full4,880-probe constraints and execution/review evidence are also retained there, rather than copied into Git. Analysis's original39-entry manifest still authenticates the unchanged measured report and inputs at their original paths; the separate56-entry archive manifest binds the durable copies.

Selected small, byte-identical outputs copied into this task directory for publication:

- `calibration_measurements_20261203cal02.json`
- `calibration_stream_ownership_20261203cal02.json`
- `calibration_clock_bound_diagnosis_20261203cal02.json`

The original plan/submission/profiles and the measured report/review are published alongside these outputs. Neither reviewed report was rewritten for this publication step.

## Storage operation and limits

The initial ordinary `mkdir` was refused because the existing task parent is root-owned0755. After verifying the exact absence/path and noninteractive sudo access, the lead used sudo only to create the new derived directory and assign that directory to the personal user. No parent, native capture, existing file content, ownership or permission changed. A tar stream copied the selected existing evidence; an independent remote56-file SHA256 manifest matched every local file. Credential-value/private-key scans passed before copying and staging. No GPU was allocated for archival.

The user chose no further TrackA capture/control preparation. Its genuine negative result and spending blockers remain. Current closeout is limited to this publication and the existing C/F031 CPU integration; no new GPU work is authorized by this release record.
