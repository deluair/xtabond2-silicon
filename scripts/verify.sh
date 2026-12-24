#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[1/6] Read-only Gate 1: checking zero .github/workflows & pinned data/manifest.json SHA-256 receipts..."
if [[ -d ".github/workflows" ]]; then
    echo "ERROR: .github/workflows must not exist (CI is strictly local)." >&2
    exit 1
fi
python3 - <<'EOF'
import hashlib
import json
import pathlib
import sys

manifest = json.loads(pathlib.Path("data/manifest.json").read_text(encoding="utf-8"))
verified = 0
for entry in manifest["files"]:
    path = pathlib.Path(entry["file"])
    if not path.is_file():
        print(f"ERROR: Missing manifest file {path}", file=sys.stderr)
        sys.exit(1)
    actual_size = path.stat().st_size
    if actual_size != entry["size_bytes"]:
        print(f"ERROR: Size mismatch for {path}: {actual_size} != {entry['size_bytes']}", file=sys.stderr)
        sys.exit(1)
    actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual_sha != entry["sha256"]:
        print(f"ERROR: SHA-256 mismatch for {path}: {actual_sha} != {entry['sha256']}", file=sys.stderr)
        sys.exit(1)
    verified += 1
print(f"Verified {verified}/{len(manifest['files'])} pinned dataset manifest SHA-256 receipts.")
EOF

echo "[2/6] Emitting dist/xtabond2_arm64 and auditing binary hygiene..."
mkdir -p dist build
PYTHONPATH=. python3 silicon/kernel_xtabond2.py
codesign -vvv dist/xtabond2_arm64
nm -u dist/xtabond2_arm64

echo "[3/6] Compiling matched C baselines (scalar + 2x4 NEON-blocked, -O3 and -O3 -ffast-math)..."
clang -O3 -mcpu=native -Wall -Wextra -Werror -lm baselines/c/xtabond2_c.c -o build/xtabond2_c
clang -O3 -ffast-math -mcpu=native -Wall -Wextra -Werror -lm baselines/c/xtabond2_c.c -o build/xtabond2_c_fast
clang -O3 -mcpu=native -Wall -Wextra -Werror -lm baselines/c/xtabond2_c_simd.c -o build/xtabond2_c_simd
clang -O3 -ffast-math -mcpu=native -Wall -Wextra -Werror -lm baselines/c/xtabond2_c_simd.c -o build/xtabond2_c_simd_fast

echo "[4/6] Running ruff lint check..."
uvx ruff check silicon/ baselines/python/ benchmarks/ scripts/ tests/

echo "[5/6] Running pytest (hygiene, StataNow 19.5 SE parity, 4-way sweep, Jacobi fallback, safety guards)..."
PYTHONPATH=. uv run --with numpy,scipy,pytest pytest -q

echo "[6/6] Running cost-guard check (zero hosted CI billing)..."
if [[ -x "$HOME/dotfiles/bin/gh-actions-cost-guard" ]]; then
    "$HOME/dotfiles/bin/gh-actions-cost-guard" "$REPO_ROOT"
else
    echo "gh-actions-cost-guard not installed on this host; verified zero .github/workflows in Gate 1."
fi

echo "ALL 6 GATES PASSED."
