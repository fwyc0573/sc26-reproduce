"""Require complete per-rank work, gradients, optimizer state and model state equality."""

from compare_dense_work_audits import gradients, identity


def compare_state(native, fake, replay):
    """Separate exact numerical qualification from all timing acceptance claims."""
    expected_steps = native["steps"]
    actual_steps = fake["steps"]
    results = []
    for ordinal, (expected, actual) in enumerate(zip(expected_steps, actual_steps)):
        checks = {"forward_count": expected["forward_count"] > 0
                    and expected["forward_count"] == actual["forward_count"],
                  "backward_count": expected["backward_count"] > 0
                    and expected["backward_count"] == actual["backward_count"],
                  "batches": identity(expected["batches"]) == identity(actual["batches"]),
                  "pipeline": identity(expected["pipeline"]) == identity(actual["pipeline"])}
        for name in ("pre_dp_grads", "post_dp_grads", "grads_before_optimizer"):
            checks[name] = bool(expected.get(name)) and bool(actual.get(name)) and gradients(
                expected[name], actual[name])["exact"]
        for name in ("optimizer_state", "model_weights_after_optimizer", "scheduler_before_step"):
            checks[name] = name in expected and name in actual and identity(expected[name]) == identity(actual[name])
        optimizer_fields = ("update_successful", "grad_norm", "grad_norm_finite", "num_zeros",
                            "grad_scale_func_set", "loss_scale", "unscale_calls_total", "scaler_updates")
        checks["optimizer_scalars"] = all(name in expected["optimizer"] and name in actual["optimizer"]
            and expected["optimizer"][name] == actual["optimizer"][name] for name in optimizer_fields)
        checks["successful_finite_update"] = (expected["optimizer"]["update_successful"]
            and expected["optimizer"]["grad_norm_finite"] is True
            and actual["optimizer"]["update_successful"]
            and actual["optimizer"]["grad_norm_finite"] is True)
        step_replay = replay.get("steps", [])[ordinal] if ordinal < len(replay.get("steps", [])) else None
        checks["strict_collective_replay"] = bool(step_replay and step_replay["step"] == ordinal
            and step_replay["collectives"] and all(row["local_input_exact"] and row["output_exact"]
                for row in step_replay["collectives"]))
        results.append({"step": ordinal, "checks": checks, "exact": all(checks.values())})
    completed = native.get("execution_completed") and fake.get("execution_completed") and replay.get("completed")
    complete_steps = bool(expected_steps) and len(expected_steps) == len(actual_steps) == len(replay.get("steps", []))
    rank_matches = native["logical_rank"] == fake["logical_rank"]
    return {"rank": native["logical_rank"], "native_completed": bool(native.get("execution_completed")),
            "fake_completed": bool(fake.get("execution_completed")), "rank_matches": rank_matches,
            "complete_steps": complete_steps, "steps": results,
            "exact": bool(completed and complete_steps and rank_matches and all(row["exact"] for row in results)),
            "scope": "Exact local/reduced work and optimizer/model state; not timing acceptance."}
