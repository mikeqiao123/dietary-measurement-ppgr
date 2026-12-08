#!/usr/bin/env bash
set -euo pipefail
# Run only from this public repository, never from the author bundle.
cd "$(dirname "$0")/.."
python scripts/verify_repository.py
if [ ! -d .git ]; then echo 'Use the supplied repository Git bundle, or initialise this directory with git first.' >&2; exit 1; fi
gh auth status
gh repo create dietary-measurement-ppgr --public --source . --remote origin --push
git push origin 2026.12.08-rc1
