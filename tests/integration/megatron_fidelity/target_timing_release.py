"""Read one frozen plan and its exclusively published strict, unit, rank and matrix releases."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import target_dense_timing_matrix as timing
from target_dense_timing_matrix import require, sha256
from target_timing_cases import get_case


def utc():
    return datetime.now(timezone.utc).isoformat()


def ref(path):
    return {"path": str(path), "sha256": sha256(path)}


def attempt_rows(plan, rank, unit, attempt):
    contract = plan["units"][f"rank{rank}/{unit}"]
    require(type(attempt) is int and attempt in contract["attempts"], "Unregistered attempt")
    directory = Path(plan["cloud_directory"]) / contract["directory"].format(attempt=attempt)
    if unit == "strict":
        source = next(row for row in plan["commands"] if row["rank"] == rank and row["mode"] == "off")
        argv = list(source["command"])
        i = argv.index("--timing-mode")
        del argv[i:i+2]
        argv[argv.index("--output-directory") + 1] = str(directory / "samples")
        return directory, [{"tag": "strict", "command": argv, "log": str(directory / "strict.log"),
            "rank_business": str(directory / "samples/business.json"),
            "audit": str(directory / f"samples/audit/rank{rank}.json")}]
    rows = []
    for tag in contract["members"]:
        row, = (row for row in plan["commands"] if row["tag"] == tag)
        old, new = row["directory"], str(directory / tag)
        argv = [arg.replace(old + "/", new + "/") for arg in row["command"]]
        rows.append({**row, **{key: value.replace(old, new, 1) for key, value in row.items()
                               if isinstance(value, str) and (value == old or value.startswith(old + "/"))}, "command": argv})
    return directory, rows


def strict_content(case, rank, business, binding=None):
    from target_dense_fake_work import comparison_fields
    timing.ordinary_capture(business)
    required_initial, fields = comparison_fields(case)
    comparison = business["comparison"]
    initial = comparison["initial_fields_equal"]
    if case.overlap_grad_reduce:
        require(comparison.get("excluded_state_fields") == ["pre_dp_grads"] and comparison.get("state_comparison_policy") ==
                "pre_dp_grads_observational_native_capture_waits_for_bucket_reductions", "Strict overlap policy changed")
    else:
        require(not comparison.get("excluded_state_fields"), "Strict replay excluded state fields")
    steps = comparison["steps"]
    require(business["case"] == case.name and business["rank"] == rank and not business.get("timing_mode")
            and business["recorded_state_steps"] == 15 and business["passed"] is True and business["execution_completed"] is True
            and comparison["exact"] is True and set(initial) == set(required_initial) and all(v is True for v in initial.values())
            and [s["ordinal"] for s in steps] == list(range(15))
            and all(s["exact"] is True and all(s["fields_equal"].get(k) is True for k in fields)
                    and all(v is True for v in s["fields_equal"].values()) for s in steps),
            "Strict replay did not exactly match native per-step state for this rank")
    if case.dense_te:
        from probe_target_model_constructors import check_recorded_attention
        check_recorded_attention(case, business)
    if case.context_operands:
        from context_operands import report_identity
        report_identity(case, rank, business, binding)
    if case.context_operands or case.pp > 2:
        require(business.get("pipeline_receives") == case.steps * case.pipeline_receives_per_step(rank), "Incomplete strict pipeline window")


def check_audit_window(case, rank, window, binding):
    require(window["logical_rank"] == rank and window["execution_completed"] is True and len(window["steps"]) == 15,
            "Incomplete strict rank audit")
    if case.context_operands:
        require(window["case"] == case.name and window["steps"] == list(range(case.steps)) and
                window["local_sends"] == [s['endpoints_consumed'] // 2 for s in binding['context_steps']],
                "Strict audit window or CP local sends differ from the qualification")


def strict_verdict(case, rank, business, audit, binding=None):
    strict_content(case, rank, business, binding)
    if case.dense_te:
        from probe_target_model_constructors import check_recorded_attention
        if case.attention_deterministic or 'case' in audit:
            require(audit.get('case') == case.name, 'Strict rank audit belongs to another case')
        check_recorded_attention(case, audit)
    window = {k: audit[k] for k in ("logical_rank", "execution_completed")}
    window["steps"] = [step["iteration"] for step in audit["steps"]]
    if case.context_operands:
        from context_operands import audit_sends
        window.update(case=audit['case'], local_sends=[])
        for i, step in enumerate(audit['steps']):
            require(isinstance(step.get('returned_loss'), dict) and bool(step['returned_loss']) ==
                    (rank in case.stage_ranks(case.pp - 1)), f"rank {rank} step {i}: missing direct loss evidence")
            window['local_sends'].append(audit_sends(case, rank, i, step.get('context_local_sends', [])))
    check_audit_window(case, rank, window, binding)
    return window


def check_board(strict, timed):
    require(all(strict[k] == timed[k] for k in ("pci_device_id", "memory")), "H800 board differs from strict certificate")


def check_placement(placement, plan):
    require(placement["runtime"] == plan["policy"]["runtime"] and placement["node"]
            and placement["pci_device_id"].lower() == plan["policy"]["pci_device_id"].lower()
            and re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", placement["uuid"]),
            "Unit placement or runtime outside frozen class")


class MatrixRelease:
    def __init__(self, path, expected=None, *, cloud=False, locate=Path):
        self.path = Path(path).resolve()
        self.chain = {}
        self.plan = self.read(self.path, expected)
        self.sha = self.chain[str(self.path)]
        timing.validate_matrix(self.plan)
        self.case = get_case(self.plan["case"])
        self.marker = self.plan["marker"]
        self.cloud = cloud
        self.locate = locate
        self.artifacts = {}

    def read(self, path, expected=None):
        raw = Path(path).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        require(expected is None or expected == digest, f"Changed release digest: {path}")
        require(self.chain.setdefault(str(path), digest) == digest, f"Release changed during resolution: {path}")
        return json.loads(raw)

    def file(self, kind, rank=None, unit=None, attempt=None):
        suffix = "" if rank is None else f"_rank{rank}"
        if unit is not None:
            require(f"rank{rank}/{unit}" in self.plan["units"], "Unknown unit")
            suffix += f"_{unit}"
        if attempt is not None:
            require(attempt in self.plan["units"][f"rank{rank}/{unit}"]["attempts"], "Unregistered attempt")
            suffix += f"_a{attempt}"
        return self.path.parent / f"{self.case.prefix}_timing_{kind}_{self.marker}{suffix}.json"

    def identity(self, rank=None, unit=None, attempt=None):
        return {"case": self.case.name, "marker": self.marker, "matrix_sha256": self.sha, **{
            k: v for k, v in (("rank", rank), ("unit", unit), ("attempt", attempt)) if v is not None}}

    def identified(self, doc, *args):
        require(all(doc.get(k) == v for k, v in self.identity(*args).items()), "Foreign matrix, rank, unit or attempt")

    def linked(self, link, path):
        require(link["path"] == str(path) and re.fullmatch(r"[a-f0-9]{64}", link["sha256"]), "Unexpected release path or digest")
        return self.read(path, link["sha256"])

    def accessible(self, path):
        return self.cloud or self.locate(timing.CLOUD).is_dir() or self.locate(path).is_file()

    def artifact(self, link, path):
        digest = link["sha256"]
        require(link["path"] == str(path) and re.fullmatch(r"[a-f0-9]{64}", digest), "Unexpected artifact path or digest")
        if str(path) not in self.artifacts:
            if self.accessible(path):
                require(sha256(self.locate(path)) == digest, f"Changed producer artifact: {path}")
            self.artifacts[str(path)] = digest
        require(self.artifacts[str(path)] == digest, "Conflicting artifact digests")

    def artifact_bytes(self, link):
        raw = self.locate(link['path']).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == link['sha256'], 'Changed producer artifact: ' + link['path'])
        return raw

    def artifact_json(self, link):
        return json.loads(self.artifact_bytes(link))

    def inputs(self, rank, initial_sha=None):
        for alias, original in self.plan["source_aliases"].items():
            digest = self.plan["source_sha256"][original]
            require(sha256(original) == digest, f"Alias source changed: {original}")
            self.artifact({"path": alias, "sha256": digest}, alias)
        inputs = self.plan["rank_inputs"][str(rank)]
        self.artifact({"path": inputs["audit"], "sha256": inputs["audit_sha256"]}, inputs["audit"])
        initial = inputs["initial"]
        path = self.locate(initial["path"])
        if self.accessible(initial["path"]):
            stat = path.stat()
            require(stat.st_size == initial["bytes"] and stat.st_mtime_ns == initial["mtime_ns"], "Qualified initial state changed")
            if initial_sha is None:
                initial_sha = sha256(path)
                self.artifacts[str(initial["path"])] = initial_sha
        require(initial_sha and re.fullmatch(r"[0-9a-f]{64}", initial_sha), "Missing strict initial state digest")
        if "sha256" in initial:
            require(initial_sha == initial["sha256"], "Initial state differs from the qualified checkpoint bytes")
        self.artifact({"path": initial["path"], "sha256": initial_sha}, initial["path"])
        return initial_sha

    def context_binding(self, rank):
        """Return operand/readiness identity without opening native timing evidence."""
        if not self.case.context_operands:
            return None
        from context_operands import admit, rank_binding, require_owner_release
        files = self.case.evidence(timing.TASK)
        hashes = self.plan['source_sha256']

        def frozen(key):
            path = files[key]
            return self.read(path, hashes[str(path)])

        # These are the separately published operand capture and wire qualification
        # records.  They are required to bind CP replay inputs, but are distinct from
        # the native acceptance timing/profile/business readers in prerequisite_evidence.
        native_operands = frozen('native_business')
        qualified_operands = frozen('qualification')
        qualification_sha256 = hashes[str(files['qualification'])]
        require_owner_release(self.case, frozen('qualification_submission'), rank,
                              native_business_sha=hashes[str(files['native_business'])])
        admit(self.case, native_operands, qualified_operands,
              hashes[str(files['native_business'])], rank, hashes)

        readiness_path = self.plan.get('prerequisite_evidence', {}).get('replay_readiness')
        if readiness_path is not None:
            readiness_sha256 = hashes.get(str(readiness_path))
            require(readiness_sha256, 'Replay readiness is absent from the matrix source closure')
            readiness = self.read(readiness_path, readiness_sha256)
            require(readiness.get('case') == self.case.name and readiness.get('passed') is True
                    and readiness.get('execution_completed') is True,
                    'Replay readiness is not the published case-bound CPU gate')

        row = native_operands['ranks'][rank]
        inputs = self.plan['rank_inputs'][str(rank)]
        require((inputs['audit'], inputs['audit_sha256']) == (row['report'], row['report_sha256']),
                'Frozen rank input differs from qualified native audit')
        binding = rank_binding(self.case, rank, qualified_operands, files['qualification'],
                               qualification_sha256, row)
        producer = str(Path(__file__).with_name('target_dense_fake_work.py').resolve())
        binding['sources'][producer] = hashes[producer]
        return binding

    def dependency(self, rank, unit):
        if unit == "strict":
            return None
        path = self.file("unit", rank, "strict")
        self.unit(rank, "strict")
        return {"path": str(path), "sha256": self.chain[str(path)]}

    def attempt(self, rank, unit, attempt):
        path = self.file("loss", rank, unit, 0)
        registered = self.plan["units"][f"rank{rank}/{unit}"]["attempts"]
        require(attempt in registered, "Unregistered attempt")
        if attempt == 0:
            require(not path.exists() and not any(self.file("submission", rank, unit, n).exists() for n in registered[1:]),
                    "Attempt zero already declared lost or competing attempt exists")
            return None
        decision = self.read(path)
        self.identified(decision, rank, unit, 0)
        prior = self.linked(decision["submission"], self.file("submission", rank, unit, 0))
        self.identified(prior, rank, unit, 0)
        require(decision["dependency"] == prior["dependency"] == self.dependency(rank, unit), "Lost attempt dependency changed")
        evidence = self.linked(decision["interrupt"], self.file("interrupt", rank, unit, 0))
        work = self.linked(decision["business"], self.file("business", rank, unit, 0))
        self.identified(work, rank, unit, 0)
        terminal = decision["terminal"]
        require(decision["sample_values_unseen"] is True and decision["cause"] == evidence["cause"]
                and decision["cause"] in self.plan["policy"]["external_causes"]
                and terminal["phase"] == prior["terminal"]["phase"] in ("Failed", "Stopped")
                and terminal["uid"] == prior["uid"] == work["uid"] == evidence["rjob_uid"]
                and terminal["replica_uid"] == prior["replica_uid"] == work["replica_uid"] == evidence["replica_uid"]
                and terminal["finished_at"] and terminal["container"]["finishedAt"]
                and not work["passed"] and not work["execution_completed"] and not work.get("failed_command")
                and not work.get("error") and all(r["verdict"] in ("NOT_RUN", "RUNNING", "PASS") for r in work["commands"]),
                "Ineligible replacement evidence")
        return {"path": str(path), "sha256": self.chain[str(path)]}

    def check_unit(self, rank, unit, release):
        attempt = release["attempt"]
        self.identified(release, rank, unit, attempt)
        directory, rows = attempt_rows(self.plan, rank, unit, attempt)
        require(release["loss"] == self.attempt(rank, unit, attempt), "Invalid replacement chain")
        dependency = self.dependency(rank, unit)
        owner = self.linked(release["submission"], self.file("submission", rank, unit, attempt))
        work = self.linked(release["business"], self.file("business", rank, unit, attempt))
        for doc in (owner, work):
            self.identified(doc, rank, unit, attempt)
            require(doc["dependency"] == release["dependency"] == dependency and doc["loss"] == release["loss"], "Strict certificate or loss decision changed")
        proof = release["terminal"]
        require(proof["live_phase"] == owner["terminal"]["phase"] == "Succeeded" and
                proof["owner_exit_code"] == owner["owner_exit_code"] == 0 and proof["replica_exit_codes"] == [0]
                and proof["restart_counts"] == [0] and proof["uid"] == owner["uid"] and proof["replica_uid"] == owner["replica_uid"]
                and proof["uid"] == work["uid"] and proof["replica_uid"] == work["replica_uid"]
                and proof["name"] == owner["name"] == work["name"] and proof["replica"] == owner["replica"] == work["replica"]
                and proof["image_verified"] and proof["source_mount_verified"] and proof["isolation_verified"]
                and work["passed"] is True and work["execution_completed"] is True and owner["source_hashes_unchanged"]
                and owner["source_sha256"] == self.plan["source_sha256"], "Unit lacks a successful verified owner")
        placement = work["placement"]
        check_placement(placement, self.plan)
        require(placement["node"] == proof["node"] and placement["node"] not in owner["excluded_nodes"], "Unexpected unit node")
        self.inputs(rank, work["initial_sha256"])
        if dependency:
            strict = self.read(self.file("unit", rank, "strict"), dependency["sha256"])
            require(strict["initial_sha256"] == work["initial_sha256"], "Initial state differs from strict certificate")
            check_board(strict["placement"], placement)
        require(release["initial_sha256"] == work["initial_sha256"] and release["placement"] == placement,
                "Unit certificate differs from worker")
        binding = self.context_binding(rank)
        selected = []
        for row, result in zip(rows, work["commands"], strict=True):
            require(all(result[k] == v for k, v in row.items()) and result["verdict"] == "PASS" and result["returncode"] == 0
                    and all(result["placement"][k] == placement[k] for k in ("runtime", "node", "uuid", "pci_device_id", "memory")),
                    "Unit command, order, verdict or GPU differs from plan")
            require(all(result["finished_placement"][k] == placement[k] for k in ("runtime", "node", "uuid", "pci_device_id", "memory")),
                    "Placement changed before command completion")
            names = ["rank_business", "log", "audit" if unit == "strict" else "trace"]
            if row.get("profile"):
                names.append("profile")
            for name in names:
                self.artifact(result["artifacts"][name], row[name])
            if unit == "strict":
                strict_content(self.case, rank, result["strict_business"], binding)
                check_audit_window(self.case, rank, result["audit_window"], binding)
                if self.accessible(row["audit"]):
                    business = self.artifact_json(result["artifacts"]["rank_business"])
                    window = strict_verdict(self.case, rank, business, self.artifact_json(result["artifacts"]["audit"]), binding)
                    require(window == result["audit_window"] and business == result["strict_business"],
                            "Sealed strict evidence differs from published artifacts")
            else:
                if binding:
                    require(result.get("context_completion") == timing.context_completion(binding),
                            "Timed worker did not attest the qualified CP inventory")
                    require(result.get('trace_sha256') == result['artifacts']['trace']['sha256'], 'CP trace did not match sealed sidecar')
                if self.accessible(row["rank_business"]):
                    business = self.artifact_json(result['artifacts']['rank_business'])
                    if binding:
                        require(business.get('trace_sha256') == result['trace_sha256'], 'CP sidecar refers to another trace')
                    lines = self.artifact_bytes(result['artifacts']['trace']).decode().splitlines()
                    timing.validate_capture(business, row, lines, binding=binding)
                selected.append(row)
        return selected

    def unit(self, rank, unit, link=None):
        path = self.file("unit", rank, unit)
        release = self.linked(link, path) if link is not None else self.read(path)
        return self.check_unit(rank, unit, release)

    def rank_units(self, rank):
        prefix = f"rank{rank}/"
        return sorted(key[len(prefix):] for key in self.plan["units"] if key.startswith(prefix))

    def rank(self, rank):
        links = []
        placements = {}
        for unit in ["strict", *(u for u in self.rank_units(rank) if u != "strict")]:
            self.unit(rank, unit)
            path = self.file("unit", rank, unit)
            link = {"path": str(path), "sha256": self.chain[str(path)]}
            links.append(link)
            placements[unit] = self.linked(link, path)["placement"]
        return {**self.identity(rank), "units": links, "placements": placements}

    def matrix(self, *, include_native=True):
        ranks = []
        for rank in range(self.case.world):
            path = self.file("rank", rank)
            require(self.read(path) == self.rank(rank), "Rank manifest membership differs from releases")
            ranks.append({"path": str(path), "sha256": self.chain[str(path)]})
        qualification = ref(timing.operand_evidence(self.case)["qualification"])
        require(self.plan["source_sha256"].get(qualification["path"]) == qualification["sha256"],
                "Changed operand qualification reference")
        result = {**self.identity(), "ranks": ranks, "qualification": qualification,
                  "artifacts": dict(sorted(self.artifacts.items()))}
        if include_native:
            native = self.plan["prerequisite_evidence"]["native_timing_reference"]
            references = {k: ref(v) for k, v in native.items() if k != "marker"}
            require(all(self.plan["source_sha256"].get(link["path"]) == link["sha256"] for link in
                        references.values()), "Changed native timing reference")
            result.update(native=references, native_marker=native["marker"])
        return result

    def resolve(self, kind, native_marker):
        commands, placements = [], {}
        if kind in ("formal", "predict"):
            release = self.read(self.file("matrix"))
            self.identified(release)
            if kind == "formal":
                require(native_marker == release["native_marker"] and release == self.matrix(),
                        "Matrix release or native reference differs")
                for link in (*release["native"].values(), release["qualification"]):
                    require(self.plan["source_sha256"].get(link["path"]) == link["sha256"],
                            "Native or qualification freeze differs")
                    self.chain[link["path"]] = link["sha256"]
            else:
                # Prediction validates the released replay and operand/readiness
                # identity, while deliberately excluding native acceptance timing.
                expected = self.matrix(include_native=False)
                for key, value in expected.items():
                    require(release.get(key) == value, "Matrix or operand release differs")
                qualification = expected["qualification"]
                self.chain[qualification["path"]] = qualification["sha256"]
        else:
            require(kind == "admission", "Unknown replay read scope")
        for rank in range(self.case.world):
            for unit in self.rank_units(rank):
                if unit == "strict" or (kind == "admission" and unit.split("_")[0] != "rep0"):
                    continue
                commands.extend(self.unit(rank, unit))
                placements[f"rank{rank}/{unit}"] = self.read(self.file("unit", rank, unit))["placement"]
        return {"commands": commands, "placements": placements, "chain": dict(self.chain), "artifacts": dict(self.artifacts)}
