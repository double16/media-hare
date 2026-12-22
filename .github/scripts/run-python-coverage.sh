#!/usr/bin/env bash
set -euo pipefail

repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
report_dir="$repository_root"
if [[ "${1:-}" == "--report-dir" ]]; then
  if [[ $# -lt 2 || -z "$2" ]]; then
    echo "Usage: $0 [--report-dir DIR] [pytest arguments...]" >&2
    exit 2
  fi
  report_dir="$2"
  shift 2
fi

mkdir -p "$report_dir"
report_dir="$(cd "$report_dir" && pwd)"
export UV_CACHE_DIR="$repository_root/.uv-cache"
export COVERAGE_FILE="${COVERAGE_FILE:-$report_dir/.coverage}"
if [[ "$(uname -s)" == Darwin ]]; then
  export KMP_DUPLICATE_LIB_OK="${KMP_DUPLICATE_LIB_OK:-TRUE}"
fi

cd "$repository_root/dvrprocess"
uv run --no-project pytest . -q --tb=short "$@" \
  --cov=. \
  --cov-config="$repository_root/pyproject.toml" \
  --cov-branch \
  --cov-report="xml:$report_dir/coverage.xml" \
  --cov-report="html:$report_dir/htmlcov" \
  --cov-report="json:$report_dir/coverage.json" \
  --cov-report=term-missing
