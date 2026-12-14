#!/usr/bin/env bash
# Top-level training reproduction entrypoint delegating to scripts/reproduce_train.sh.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${SCRIPT_DIR}/scripts/reproduce_train.sh" "$@"
