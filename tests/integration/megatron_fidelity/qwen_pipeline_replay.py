"""Resolve CPU-validated native pipeline tensors for one fake case and rank."""

from pathlib import Path
import re


def replay_directory(ready, case, rank, steps, microbatches, check_files=True):
    if not ready["execution_completed"]:
        raise ValueError("Native pipeline replay has not completed CPU validation")
    selected = [row for row in ready["case_ranks"] if (row["case"], row["rank"]) == (case, rank)]
    if len(selected) != 1:
        raise ValueError("Native pipeline replay must contain exactly one selected case/rank")
    row = selected[0]
    directory = Path(row["directory"]).resolve()
    directory.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    if directory.name != "rank" + str(rank) or directory.parent.name != case:
        raise ValueError("Native pipeline replay directory differs from its case/rank identity")
    keys = set()
    filenames = set()
    for tensor in row["tensors"]:
        filename = tensor["filename"]
        match = re.fullmatch(r"(activation|grad)_to_rank(\d+)_iter(\d+)_mb(\d+)\.pt", filename)
        if match is None or int(match[2]) != rank or filename in filenames:
            raise ValueError("Native pipeline replay repeats or misidentifies a tensor filename")
        filenames.add(filename)
        keys.add((int(match[3]), int(match[4])))
        if check_files:
            stat = (directory / filename).stat()
            if (stat.st_size, stat.st_mtime_ns) != (tensor["bytes"], tensor["mtime_ns"]):
                raise ValueError("Native pipeline tensor changed since CPU validation: " + filename)
    expected = {(step, microbatch) for step in range(steps) for microbatch in range(microbatches)}
    if keys != expected or len(filenames) != len(expected):
        raise ValueError("Native pipeline replay does not cover the selected complete-step window")
    if check_files and {path.name for path in directory.iterdir()} != filenames:
        raise ValueError("Native pipeline replay directory changed since CPU validation")
    return directory
