#!/usr/bin/env bash
# Keep Python assertions active even when the caller enables optimization.
unset PYTHONOPTIMIZE
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[1/6] Read-only Gate 1: checking zero .github/workflows & pinned data/manifest.json SHA-256 receipts..."
if [[ -d ".github/workflows" ]] || find .github -type f \( -name '*.yml' -o -name '*.yaml' \) 2>/dev/null | grep -q .; then
    echo "ERROR: Hosted GitHub Actions workflow files must not exist (CI is strictly local)." >&2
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
raw_verified = 0
for entry in manifest.get("raw_sources", []):
    path = pathlib.Path(entry["file"])
    if path.is_file():
        if path.stat().st_size != entry["size_bytes"]:
            print(f"ERROR: Raw size mismatch for {path}", file=sys.stderr)
            sys.exit(1)
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            print(f"ERROR: Raw SHA-256 mismatch for {path}", file=sys.stderr)
            sys.exit(1)
        raw_verified += 1
print(
    f"Verified {verified}/{len(manifest['files'])} pinned derived fixtures "
    f"(and {raw_verified}/{len(manifest.get('raw_sources', []))} local raw sources)."
)
EOF

echo "[2/6] Emitting dist/xtabond2_arm64 and auditing binary hygiene..."
mkdir -p dist build
PYTHONPATH=. python3 silicon/kernel_xtabond2.py
codesign -vvv dist/xtabond2_arm64
nm -u dist/xtabond2_arm64

echo "[3/6] Compiling matched C baselines (triangular scalar + 2x4 NEON-blocked, -O3 and -O3 -ffast-math)..."
clang -O3 -mcpu=native -Wall -Wextra -Werror -lm baselines/c/xtabond2_c.c -o build/xtabond2_c
clang -O3 -ffast-math -mcpu=native -Wall -Wextra -Werror -lm baselines/c/xtabond2_c.c -o build/xtabond2_c_fast
clang -O3 -mcpu=native -Wall -Wextra -Werror -lm baselines/c/xtabond2_c_simd.c -o build/xtabond2_c_simd
clang -O3 -ffast-math -mcpu=native -Wall -Wextra -Werror -lm baselines/c/xtabond2_c_simd.c -o build/xtabond2_c_simd_fast

echo "[4/6] Running ruff lint & live README parity/disassembly sync check..."
uvx ruff check silicon/ baselines/python/ benchmarks/ scripts/ tests/
python3 scripts/sync_readme.py --check

echo "[5/6] Running pytest with locked dependencies (uv.lock)..."
PYTHONPATH=. uv run --extra bench --frozen pytest -q

echo "[6/6] Confirming strict local-CI hygiene (zero hosted workflow files)..."
if [[ -d ".github/workflows" ]]; then
    echo "ERROR: .github/workflows must not exist." >&2
    exit 1
fi
echo "Verified zero hosted CI workflows."

echo "ALL 6 GATES PASSED."
