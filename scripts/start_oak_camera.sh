#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/internal/runtime_profile.sh"
pvsg_load_profile_arg "$@"
shift "$PVSG_PROFILE_ARG_COUNT"
exec "$script_dir/../bag_record/start_oak.sh" "$@"
