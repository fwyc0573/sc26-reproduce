#!/usr/bin/env bash

# Shared fail-fast helpers for the SC26 AE entry scripts.

ae_die() {
    printf '[ERROR] %s\n' "$*" >&2
    return 1
}

ae_require_command() {
    local command_name=${1:-}
    [[ -n "${command_name}" ]] || ae_die "Command name must not be empty."
    command -v -- "${command_name}" >/dev/null 2>&1 || \
        ae_die "Required command is missing: ${command_name}"
}

ae_require_file() {
    local path=${1:-}
    [[ -f "${path}" ]] || ae_die "Required file is missing: ${path}"
}

ae_require_dir() {
    local path=${1:-}
    [[ -d "${path}" ]] || ae_die "Required directory is missing: ${path}"
}

ae_require_enum() {
    local variable_name=${1:-}
    local value=${2:-}
    shift 2 || return 1
    local allowed_value

    [[ -n "${variable_name}" ]] || ae_die "Variable name must not be empty."
    for allowed_value in "$@"; do
        if [[ "${value}" == "${allowed_value}" ]]; then
            return 0
        fi
    done
    ae_die "${variable_name} must be one of: $*; got '${value}'."
}

ae_require_positive_int() {
    local variable_name=${1:-}
    local value=${2:-}
    [[ "${value}" =~ ^[1-9][0-9]*$ ]] || \
        ae_die "${variable_name} must be a positive integer; got '${value}'."
}

ae_repo_root() {
    local common_dir
    common_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd) || return 1
    cd -- "${common_dir}/../.." && pwd
}

ae_model_output_dir() {
    local model_key=${1:-}
    local task_key=${2:-}
    local output_root

    ae_require_enum "model key" "${model_key}" gpt175b qwen3_a30b dsv3 || return 1
    ae_require_enum "task key" "${task_key}" task1 task2 task3 || return 1
    output_root=${AE_OUTPUT_ROOT:-"$(ae_repo_root)/SC26-AE/output"}
    [[ "${output_root}" == /* ]] || ae_die "AE_OUTPUT_ROOT must be an absolute path: ${output_root}"
    printf '%s/%s/%s\n' "${output_root%/}" "${model_key}" "${task_key}"
}

ae_validate_repo_relative_path() {
    local variable_name=$1
    local path=$2
    [[ -n "${path}" ]] || ae_die "${variable_name} must not be empty."
    [[ "${path}" != /* ]] || ae_die "${variable_name} must be repository-relative: ${path}"
    [[ "${path}" != *'..'* ]] || ae_die "${variable_name} must not contain '..': ${path}"
    [[ "${path}" != *$'\n'* ]] || ae_die "${variable_name} must not contain a newline."
}

ae_source_manifest_entry_at() {
    local repo_root=$1
    local outer_commit=$2
    local source_path=$3
    local manifest manifest_line manifest_path manifest_commit manifest_tree
    local source_tree sidecar found=0 current_head
    local -a fields

    current_head=$(git -C "${repo_root}" rev-parse HEAD 2>/dev/null) || {
        ae_die "Cannot resolve current outer commit."
        return 1
    }
    if [[ "${outer_commit}" == HEAD || "${outer_commit}" == "${current_head}" ]]; then
        manifest=$(cat "${repo_root}/SC26-AE/vendored_source_manifest.tsv" 2>/dev/null) || {
            ae_die "Vendored source manifest is missing at ${outer_commit}."
            return 1
        }
    else
        manifest=$(git -C "${repo_root}" show \
            "${outer_commit}:SC26-AE/vendored_source_manifest.tsv" 2>/dev/null) || {
            ae_die "Vendored source manifest is missing at ${outer_commit}."
            return 1
        }
    fi
    grep -Fqx '# schema_version=sc26-ae-vendored-source-manifest-v1' <<<"${manifest}" || {
        ae_die "Vendored source manifest schema is invalid at ${outer_commit}."
        return 1
    }
    source_tree=$(git -C "${repo_root}" rev-parse \
        "${outer_commit}:${source_path}" 2>/dev/null) || {
        ae_die "Vendored source tree is missing at ${outer_commit}: ${source_path}"
        return 1
    }
    [[ "$(git -C "${repo_root}" cat-file -t "${source_tree}" 2>/dev/null)" == tree ]] || {
        ae_die "Source path is not a vendored tree at ${outer_commit}: ${source_path}"
        return 1
    }
    sidecar=$(git -C "${repo_root}" show \
        "${outer_commit}:${source_path}/.source_commit" 2>/dev/null | tr -d '[:space:]') || {
        ae_die "Vendored source identity is missing at ${outer_commit}: ${source_path}"
        return 1
    }
    [[ "${sidecar}" =~ ^[0-9a-f]{40}$ ]] || {
        ae_die "Invalid vendored source identity at ${outer_commit}: ${source_path}"
        return 1
    }

    while IFS= read -r manifest_line; do
        [[ -n "${manifest_line}" ]] || continue
        [[ "${manifest_line}" == \#* ]] && continue
        IFS=$'\t' read -r -a fields <<<"${manifest_line}"
        [[ "${#fields[@]}" -eq 3 ]] || {
            ae_die "Vendored source manifest entry is malformed: ${manifest_line}"
            return 1
        }
        manifest_path=${fields[0]}
        manifest_commit=${fields[1]}
        manifest_tree=${fields[2]}
        [[ "${manifest_commit}" =~ ^[0-9a-f]{40}$ &&
            "${manifest_tree}" =~ ^[0-9a-f]{40}$ ]] || {
            ae_die "Vendored source manifest identity is malformed: ${manifest_line}"
            return 1
        }
        [[ "${manifest_path}" == "${source_path}" ]] || continue
        (( found == 0 )) || {
            ae_die "Vendored source manifest has duplicate entry: ${source_path}"
            return 1
        }
        found=1
        [[ "${manifest_commit}" == "${sidecar}" ]] || {
            ae_die "Vendored source manifest commit differs from .source_commit: ${source_path}"
            return 1
        }
        [[ "${manifest_tree}" == "${source_tree}" ]] || {
            ae_die "Vendored source tree differs from its manifest identity: ${source_path}"
            return 1
        }
    done <<<"${manifest}"
    (( found == 1 )) || {
        ae_die "Vendored source manifest entry is missing: ${source_path}"
        return 1
    }
    printf '%s\n' "${sidecar}"
}

ae_source_commit_at() {
    local outer_commit=${1:-}
    local source_path=${2:-}
    local repo_root=${3:-}
    local source_object source_type

    [[ -n "${repo_root}" ]] || repo_root=$(ae_repo_root) || return 1
    ae_validate_repo_relative_path "source path" "${source_path}" || return 1
    [[ -n "${outer_commit}" ]] || {
        ae_die "Outer commit must not be empty."
        return 1
    }
    source_object=$(git -C "${repo_root}" rev-parse \
        "${outer_commit}:${source_path}" 2>/dev/null) || {
        ae_die "Cannot resolve source object at ${outer_commit}: ${source_path}"
        return 1
    }
    [[ "${source_object}" =~ ^[0-9a-f]{40}$ ]] || {
        ae_die "Invalid source object at ${outer_commit}: ${source_path}"
        return 1
    }
    source_type=$(git -C "${repo_root}" cat-file -t "${source_object}" 2>/dev/null || true)
    if [[ -z "${source_type}" ]]; then
        local tree_entry tree_mode tree_kind tree_oid tree_name
        tree_entry=$(git -C "${repo_root}" ls-tree "${outer_commit}" -- "${source_path}" 2>/dev/null) || {
            ae_die "Cannot inspect source object at ${outer_commit}: ${source_path}"
            return 1
        }
        read -r tree_mode tree_kind tree_oid tree_name <<<"${tree_entry}"
        [[ "${tree_mode}" == 160000 && "${tree_kind}" == commit &&
            "${tree_oid}" == "${source_object}" && "${tree_name}" == "${source_path}" ]] || \
            ae_die "Source object is not a valid gitlink at ${outer_commit}: ${source_path}"
        source_type=commit
    fi
    case "${source_type}" in
        commit)
            printf '%s\n' "${source_object}"
            ;;
        tree)
            if [[ "${outer_commit}" != HEAD ]] && ! git -C "${repo_root}" cat-file -e \
                "${outer_commit}:SC26-AE/vendored_source_manifest.tsv" 2>/dev/null; then
                local historical_sidecar
                historical_sidecar=$(git -C "${repo_root}" show \
                    "${outer_commit}:${source_path}/.source_commit" 2>/dev/null | tr -d '[:space:]') || {
                    ae_die "Vendored source identity is missing at ${outer_commit}: ${source_path}"
                    return 1
                }
                [[ "${historical_sidecar}" =~ ^[0-9a-f]{40}$ ]] || {
                    ae_die "Invalid vendored source identity at ${outer_commit}: ${source_path}"
                    return 1
                }
                printf '%s\n' "${historical_sidecar}"
                return 0
            fi
            ae_source_manifest_entry_at "${repo_root}" "${outer_commit}" "${source_path}"
            ;;
        *)
            ae_die "Source path is neither a gitlink commit nor a vendored tree: ${source_path}"
            ;;
    esac
}

ae_source_tree_at() {
    local outer_commit=${1:-}
    local source_path=${2:-}
    local repo_root=${3:-}
    local source_object source_type

    [[ -n "${repo_root}" ]] || repo_root=$(ae_repo_root) || return 1
    ae_validate_repo_relative_path "source path" "${source_path}" || return 1
    [[ -n "${outer_commit}" ]] || {
        ae_die "Outer commit must not be empty."
        return 1
    }
    source_object=$(git -C "${repo_root}" rev-parse \
        "${outer_commit}:${source_path}" 2>/dev/null) || {
        ae_die "Cannot resolve source object at ${outer_commit}: ${source_path}"
        return 1
    }
    source_type=$(git -C "${repo_root}" cat-file -t "${source_object}" 2>/dev/null) || {
        ae_die "Cannot inspect source object at ${outer_commit}: ${source_path}"
        return 1
    }
    [[ "${source_type}" == tree ]] || {
        ae_die "Source path is not a vendored tree at ${outer_commit}: ${source_path}"
        return 1
    }
    if [[ "${outer_commit}" != HEAD ]] && ! git -C "${repo_root}" cat-file -e \
        "${outer_commit}:SC26-AE/vendored_source_manifest.tsv" 2>/dev/null; then
        local historical_sidecar
        historical_sidecar=$(git -C "${repo_root}" show \
            "${outer_commit}:${source_path}/.source_commit" 2>/dev/null | tr -d '[:space:]') || {
            ae_die "Vendored source identity is missing at ${outer_commit}: ${source_path}"
            return 1
        }
        [[ "${historical_sidecar}" =~ ^[0-9a-f]{40}$ ]] || {
            ae_die "Invalid vendored source identity at ${outer_commit}: ${source_path}"
            return 1
        }
        printf '%s\n' "${source_object}"
        return 0
    fi
    ae_source_manifest_entry_at "${repo_root}" "${outer_commit}" "${source_path}" >/dev/null || return 1
    printf '%s\n' "${source_object}"
}

ae_source_commit() {
    local source_path=${1:-}
    ae_source_commit_at HEAD "${source_path}" "$(ae_repo_root)"
}

ae_assert_source_clean() {
    local source_path=${1:-}
    local repo_root status source_file source_commit

    ae_validate_repo_relative_path "source path" "${source_path}" || return 1
    repo_root=$(ae_repo_root) || return 1
    ae_require_dir "${repo_root}/${source_path}" || return 1
    source_file="${repo_root}/${source_path}/.source_commit"
    if [[ -f "${source_file}" ]]; then
        source_commit=$(tr -d '[:space:]' <"${source_file}") || \
            ae_die "Failed to read source identity: ${source_file}"
        [[ "${source_commit}" =~ ^[0-9a-f]{40}$ ]] || {
            ae_die "Invalid source identity in ${source_file}: ${source_commit}"
            return 1
        }
        [[ ! -e "${repo_root}/${source_path}/.git" ]] || {
            ae_die "Vendored source directory must not contain Git metadata: ${source_path}"
            return 1
        }
        status=$(git -C "${repo_root}" status --short --untracked-files=all -- "${source_path}") || {
            ae_die "Failed to inspect vendored source status: ${source_path}"
            return 1
        }
        [[ -z "${status}" ]] || {
            ae_die "Vendored source directory is not clean: ${source_path}"
            return 1
        }
        ae_source_commit_at HEAD "${source_path}" "${repo_root}" >/dev/null || return 1
        return 0
    fi

    status=$(git -C "${repo_root}/${source_path}" status --short --untracked-files=all) || {
        ae_die "Failed to inspect source status: ${source_path}"
        return 1
    }
    [[ -z "${status}" ]] || {
        ae_die "Source checkout is not clean: ${source_path}"
        return 1
    }
}
