#!/usr/bin/env bash
# Lightweight secret scanner. Defence in depth behind `.gitignore` and review.
# Deliberately dependency-free so it runs in any CI image.
#
# Usage: bash scripts/scan_secrets.sh [path ...]
# Exit:  0 = clean, 1 = potential secret found

set -uo pipefail

ROOTS=("$@")
if [ ${#ROOTS[@]} -eq 0 ]; then
  ROOTS=(".")
fi

# High-signal patterns only. Low-signal entropy heuristics are omitted on purpose:
# they produce noise that trains reviewers to ignore the gate.
PATTERNS=(
  'AKIA[0-9A-Z]{16}'                                   # AWS access key id
  'ASIA[0-9A-Z]{16}'                                   # AWS temporary key id
  'gh[pousr]_[A-Za-z0-9]{36,}'                         # GitHub tokens
  'sk-[A-Za-z0-9]{20,}'                                # OpenAI-style keys
  'hf_[A-Za-z0-9]{30,}'                                # Hugging Face tokens
  'xox[baprs]-[A-Za-z0-9-]{10,}'                       # Slack tokens
  '-----BEGIN (RSA|EC|OPENSSH|PGP) PRIVATE KEY-----'   # private keys
  '(?i)(api[_-]?key|secret[_-]?key|access[_-]?token|password)\s*[:=]\s*["'"'"'][^"'"'"']{12,}["'"'"']'
)

EXCLUDES=(
  --exclude-dir=.git
  --exclude-dir=.venv
  --exclude-dir=venv
  --exclude-dir=__pycache__
  --exclude-dir=node_modules
  --exclude=scan_secrets.sh
  --exclude=*.safetensors
  --exclude=*.bin
  --exclude=*.pt
)

status=0
for pattern in "${PATTERNS[@]}"; do
  # -I: skip binary files; -n: line numbers; -E: ERE
  matches=$(grep -RInE "${EXCLUDES[@]}" -- "$pattern" "${ROOTS[@]}" 2>/dev/null || true)
  if [ -n "$matches" ]; then
    echo "POTENTIAL SECRET (pattern: ${pattern}):"
    echo "$matches"
    echo
    status=1
  fi
done

if [ "$status" -eq 0 ]; then
  echo "OK: no secret patterns matched."
fi

exit "$status"
