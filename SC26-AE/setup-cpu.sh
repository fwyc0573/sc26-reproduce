#!/usr/bin/env bash

# Install and verify the isolated Python dependency directory used by prebaked
# CPU-only Task3. This entry point never probes CUDA, NVML, Nsight, or GPU
# runtimes and does not require root access or the system venv package.

set -euo pipefail

readonly SC26_AE_CPU_SETUP_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
readonly SC26_AE_CPU_REPO_ROOT=$(cd -- "${SC26_AE_CPU_SETUP_DIR}/.." && pwd)
readonly SC26_AE_CPU_PYTHON_INPUT=${SC26_AE_CPU_PYTHON:-python3}
readonly SC26_AE_CPU_SITE_PATH=${SC26_AE_CPU_SITE_DIR:-${SC26_AE_CPU_SETUP_DIR}/.cpu-pydeps}
readonly SC26_AE_CPU_XGBOOST_VERSION=2.1.0

sc26_ae_cpu_fail() {
    printf 'ERROR: %s\n' "$*" >&2
    exit 1
}

sc26_ae_cpu_require_command() {
    local command_name=$1
    command -v -- "${command_name}" >/dev/null 2>&1 || \
        sc26_ae_cpu_fail "Required command is missing: ${command_name}"
}

sc26_ae_cpu_field() {
    local field=$1
    local output=$2
    sed -n "s/^${field}=//p" <<<"${output}" | tail -n 1
}

sc26_ae_cpu_require_field() {
    local field=$1
    local expected=$2
    local output=$3
    local actual
    actual=$(sc26_ae_cpu_field "${field}" "${output}")
    [[ "${actual}" == "${expected}" ]] || \
        sc26_ae_cpu_fail \
            "${field} mismatch: expected '${expected}', got '${actual:-<missing>}'"
}

sc26_ae_cpu_verify_base_python() {
    local python_bin=$1
    local output version major minor

    if ! output=$("${python_bin}" - <<'PY'
import sys
print("python_version=" + ".".join(str(part) for part in sys.version_info[:3]))
PY
    ); then
        sc26_ae_cpu_fail "Cannot query the selected base Python: ${python_bin}"
    fi

    version=$(sc26_ae_cpu_field python_version "${output}")
    if [[ ! "${version}" =~ ^([0-9]+)\.([0-9]+)(\.[0-9]+)?$ ]]; then
        sc26_ae_cpu_fail \
            "Selected base Python returned an invalid version: ${version:-<missing>}"
    fi
    major=${BASH_REMATCH[1]}
    minor=${BASH_REMATCH[2]}
    if (( major < 3 || (major == 3 && minor < 9) )); then
        sc26_ae_cpu_fail \
            "Python >= 3.9 is required for CPU-only Task3; selected ${version}"
    fi
}

sc26_ae_cpu_verify_runtime() {
    local python_bin=$1
    local site_dir=$2
    local output

    if ! output=$(SC26_AE_CPU_VERIFY_SITE_DIR="${site_dir}" \
        PYTHONNOUSERSITE=1 \
        PYTHONPATH="${site_dir}" \
        "${python_bin}" - <<'PY'
import os
import pathlib
import sys

import numpy
import pandas
import xgboost

expected_xgboost = "2.1.0"
if xgboost.__version__ != expected_xgboost:
    raise RuntimeError(
        f"xgboost version mismatch: expected {expected_xgboost}, got {xgboost.__version__}"
    )

site_dir = pathlib.Path(os.environ["SC26_AE_CPU_VERIFY_SITE_DIR"]).resolve()
for module in (numpy, pandas, xgboost):
    module_path = pathlib.Path(module.__file__).resolve()
    if site_dir != module_path and site_dir not in module_path.parents:
        raise RuntimeError(
            f"{module.__name__} resolved outside the isolated dependency directory: {module_path}"
        )

print("python_version=" + ".".join(str(part) for part in sys.version_info[:3]))
print("numpy_import=True")
print("pandas_import=True")
print("xgboost_import=True")
print(f"xgboost_version={xgboost.__version__}")
PY
    ); then
        sc26_ae_cpu_fail \
            "CPU-only Task3 runtime verification failed for dependency directory: ${site_dir}"
    fi

    sc26_ae_cpu_require_field numpy_import True "${output}"
    sc26_ae_cpu_require_field pandas_import True "${output}"
    sc26_ae_cpu_require_field xgboost_import True "${output}"
    sc26_ae_cpu_require_field xgboost_version "${SC26_AE_CPU_XGBOOST_VERSION}" "${output}"
}

sc26_ae_cpu_main() {
    local base_python

    sc26_ae_cpu_require_command git
    sc26_ae_cpu_require_command sha256sum
    [[ -f "${SC26_AE_CPU_REPO_ROOT}/Echo-slowdown/training_testing/prediction_api.py" ]] || \
        sc26_ae_cpu_fail \
            "Vendored Echo predictor source is missing: Echo-slowdown/training_testing/prediction_api.py"
    [[ -f "${SC26_AE_CPU_REPO_ROOT}/megatron-sim-engine/simu_main.py" ]] || \
        sc26_ae_cpu_fail \
            "Vendored simulator entry is missing: megatron-sim-engine/simu_main.py"
    [[ "${SC26_AE_CPU_SITE_PATH}" == /* ]] || \
        sc26_ae_cpu_fail "SC26_AE_CPU_SITE_DIR must be an absolute path"
    if [[ -e "${SC26_AE_CPU_SITE_PATH}" && ! -d "${SC26_AE_CPU_SITE_PATH}" ]]; then
        sc26_ae_cpu_fail \
            "SC26_AE_CPU_SITE_DIR exists but is not a directory: ${SC26_AE_CPU_SITE_PATH}"
    fi

    base_python=$(command -v -- "${SC26_AE_CPU_PYTHON_INPUT}") || \
        sc26_ae_cpu_fail "Selected base Python is missing: ${SC26_AE_CPU_PYTHON_INPUT}"
    sc26_ae_cpu_verify_base_python "${base_python}"

    mkdir -p -- "${SC26_AE_CPU_SITE_PATH}"
    if ! "${base_python}" -m pip install \
        --disable-pip-version-check \
        --no-input \
        --upgrade \
        --no-deps \
        --target "${SC26_AE_CPU_SITE_PATH}" \
        numpy pandas scipy python-dateutil six \
        "xgboost==${SC26_AE_CPU_XGBOOST_VERSION}"; then
        sc26_ae_cpu_fail \
            "Failed to install the CPU-only Task3 dependency closure into: ${SC26_AE_CPU_SITE_PATH}"
    fi
    sc26_ae_cpu_verify_runtime "${base_python}" "${SC26_AE_CPU_SITE_PATH}"

    printf 'SC26_AE_CPU_SETUP_STATUS=verified\n'
    printf 'SC26_AE_CPU_PYTHON=%s\n' "${base_python}"
    printf 'SC26_AE_CPU_PYTHONPATH=%s\n' "${SC26_AE_CPU_SITE_PATH}"
}

sc26_ae_cpu_main "$@"
