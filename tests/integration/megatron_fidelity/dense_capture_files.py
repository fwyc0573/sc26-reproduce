"""Read original Dense capture digests through an explicitly selected personal SSH mount."""

import hashlib
import json
import os
from pathlib import Path
import pwd
import shlex
import subprocess
import sys


def ssh_digests(location, cloud, filenames):
    host, separator, mount = location.partition(":")
    user, at, machine = host.partition("@")
    if not (separator and at and user and machine and Path(mount).is_absolute()):
        raise ValueError("DENSE_CAPTURE_SSH_ROOT must identify user@host:/absolute/task/directory")
    relative = [Path(name).relative_to(cloud).as_posix() for name in filenames]
    command = shlex.join(["python3", "-", user, mount, *relative])
    with Path(__file__).open("rb") as program:
        result = subprocess.run(["ssh", "-o", "BatchMode=yes", "--", host, command],
                                stdin=program, stdout=subprocess.PIPE, check=True)
    observed = json.loads(result.stdout)
    return {str(cloud / name): digest for name, digest in observed.items()}


def mounted_digests(user, directory, names):
    root = Path(directory)
    if pwd.getpwuid(os.getuid()).pw_name != user or root.resolve(strict=True) != root:
        raise ValueError("Personal reader identity or capture root changed")
    values = {}
    for name in names:
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Capture is outside its registered cloud directory")
        path = (root / relative).resolve(strict=True)
        path.relative_to(root)
        with path.open("rb") as source:
            digest = hashlib.sha256()
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        values[name] = digest.hexdigest()
    return values


if __name__ == "__main__":
    print(json.dumps(mounted_digests(sys.argv[1], sys.argv[2], sys.argv[3:])))
