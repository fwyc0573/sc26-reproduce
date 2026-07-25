#!/usr/bin/env bash

# Unit tests for the isolated CPU-only SC'26 AE Task3 setup.
# The test uses a deterministic fake Python and performs no network access.

set -euo pipefail

REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
SETUP_CPU="${REPO_ROOT}/SC26-AE/setup-cpu.sh"
SETUP_GPU="${REPO_ROOT}/SC26-AE/setup-gpu.sh"
OLD_SETUP="${REPO_ROOT}/SC26-AE/setup.sh"
TMP_PARENT=${SC26_AE_TMP_ROOT:-${TMPDIR:-/data/ycfeng/tmp}}
mkdir -p -- "${TMP_PARENT}"
TEST_ROOT=$(mktemp -d "${TMP_PARENT%/}/sc26-ae-setup-cpu.XXXXXX")
FAKE_LOG="${TEST_ROOT}/fake-python.log"
PASS_COUNT=0

fail() {
    printf 'FAIL: %s\n' "$*" >&2
    exit 1
}

pass() {
    PASS_COUNT=$((PASS_COUNT + 1))
    printf 'PASS: %s\n' "$1"
}

run_expect_failure() {
    local expected=$1
    shift
    local output status
    set +e
    output=$("$@" 2>&1)
    status=$?
    set -e
    [[ ${status} -ne 0 ]] || fail "command unexpectedly passed: $*"
    grep -Fq -- "${expected}" <<<"${output}" || {
        printf 'Expected failure to contain: %s\n%s\n' "${expected}" "${output}" >&2
        exit 1
    }
}

[[ -f "${SETUP_CPU}" && -x "${SETUP_CPU}" ]] || fail "CPU setup entry is missing or not executable"
[[ -f "${SETUP_GPU}" && -x "${SETUP_GPU}" ]] || fail "GPU setup entry is missing or not executable"
[[ ! -e "${OLD_SETUP}" ]] || fail "legacy setup.sh still exists"
grep -Fxq 'SC26-AE/.cpu-pydeps/' "${REPO_ROOT}/.gitignore" || \
    fail "default CPU dependency directory is not ignored by Git"
pass "setup entries have explicit GPU and CPU names"

cat >"${TEST_ROOT}/fake-python" <<'SH'
#!/usr/bin/env bash
set -euo pipefail

printf '%q ' "$@" >>"${FAKE_CPU_LOG:?}"
printf '\n' >>"${FAKE_CPU_LOG}"

if [[ "${1:-}" == -m && "${2:-}" == pip && "${3:-}" == install ]]; then
    [[ "${FAKE_PIP_FAIL:-0}" == 0 ]] || exit 92
    exit 0
fi

if [[ "${1:-}" == - ]]; then
    cat >/dev/null
    if [[ -n "${PYTHONPATH:-}" ]]; then
        printf 'python_version=3.10.20\n'
        printf 'numpy_import=True\n'
        printf 'pandas_import=True\n'
        printf 'xgboost_import=True\n'
        printf 'xgboost_version=%s\n' "${FAKE_XGBOOST_VERSION:-2.1.0}"
    else
        printf 'python_version=%s\n' "${FAKE_BASE_PYTHON_VERSION:-3.10.20}"
    fi
    exit 0
fi

exit 91
SH
chmod +x "${TEST_ROOT}/fake-python"

SITE_DIR="${TEST_ROOT}/cpu-pydeps"
output=$(FAKE_CPU_LOG="${FAKE_LOG}" \
    SC26_AE_CPU_PYTHON="${TEST_ROOT}/fake-python" \
    SC26_AE_CPU_SITE_DIR="${SITE_DIR}" \
    bash "${SETUP_CPU}")
grep -Fq 'SC26_AE_CPU_SETUP_STATUS=verified' <<<"${output}" || fail "verified status is missing"
grep -Fq "SC26_AE_CPU_PYTHON=${TEST_ROOT}/fake-python" <<<"${output}" || fail "base Python path is missing"
grep -Fq "SC26_AE_CPU_PYTHONPATH=${SITE_DIR}" <<<"${output}" || fail "dependency path is missing"
grep -Fq -- "--target ${SITE_DIR}" "${FAKE_LOG}" || fail "pip target directory is incorrect"
grep -Fq 'numpy pandas scipy' "${FAKE_LOG}" || fail "CPU numerical dependency set is incorrect"
grep -Fq 'python-dateutil six' "${FAKE_LOG}" || fail "CPU transitive dependency set is incomplete"
awk '/-m pip install/ && !/--no-deps/ { exit 1 }' "${FAKE_LOG}" || \
    fail "isolated CPU installs must not resolve the global package graph"
awk '/--no-deps/ && /xgboost==2\.1\.0/ { found = 1 } END { exit !found }' "${FAKE_LOG}" || \
    fail "XGBoost must be installed without the unused NCCL dependency"
if grep -Fq 'nvidia-nccl' "${FAKE_LOG}"; then
    fail "CPU setup requested an NVIDIA NCCL package"
fi
pass "valid CPU setup installs and verifies the isolated dependency directory"

run_expect_failure "Python >= 3.9 is required" env \
    FAKE_CPU_LOG="${FAKE_LOG}" \
    FAKE_BASE_PYTHON_VERSION=3.8.18 \
    SC26_AE_CPU_PYTHON="${TEST_ROOT}/fake-python" \
    SC26_AE_CPU_SITE_DIR="${TEST_ROOT}/old-python-pydeps" \
    bash "${SETUP_CPU}"
pass "Python below 3.9 fails closed"

printf 'not-a-directory\n' >"${TEST_ROOT}/malformed-site"
run_expect_failure "exists but is not a directory" env \
    FAKE_CPU_LOG="${FAKE_LOG}" \
    SC26_AE_CPU_PYTHON="${TEST_ROOT}/fake-python" \
    SC26_AE_CPU_SITE_DIR="${TEST_ROOT}/malformed-site" \
    bash "${SETUP_CPU}"
pass "malformed dependency path fails closed"

run_expect_failure "xgboost_version mismatch" env \
    FAKE_CPU_LOG="${FAKE_LOG}" \
    FAKE_XGBOOST_VERSION=2.0.0 \
    SC26_AE_CPU_PYTHON="${TEST_ROOT}/fake-python" \
    SC26_AE_CPU_SITE_DIR="${TEST_ROOT}/wrong-xgboost-pydeps" \
    bash "${SETUP_CPU}"
pass "wrong XGBoost version fails closed"

printf 'PASS_COUNT=%d\n' "${PASS_COUNT}"
