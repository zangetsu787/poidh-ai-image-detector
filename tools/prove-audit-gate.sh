#!/usr/bin/env bash
# Prove-it test for the zero-network audit gate.
set -o pipefail
cd "$(dirname "$0")/.." || exit 1
SRC=src/sw.ts

echo "=== 1. BASELINE BUILD (expect exit 0) ==="
npm run build > baseline.log 2>&1
BASE_EXIT=$?
echo "baseline build exit: $BASE_EXIT"
tail -3 baseline.log

echo
echo "=== 2. INJECT fake fetch() into $SRC (expect build FAIL, non-zero) ==="
cp "$SRC" "$SRC.bak"
# Insert a real, unused fetch( call after the first line.
sed -i '1a const __audit_probe = () => fetch("https://example.invalid/probe");' "$SRC"
npm run build > injected.log 2>&1
INJ_EXIT=$?
echo "injected build exit: $INJ_EXIT"
grep -E "NETWORK AUDIT|Zero-network" injected.log | head -5

echo
echo "=== 3. RESTORE and rebuild (expect exit 0) ==="
mv "$SRC.bak" "$SRC"
npm run build > restored.log 2>&1
REST_EXIT=$?
echo "restored build exit: $REST_EXIT"
tail -3 restored.log

echo
echo "SUMMARY baseline=$BASE_EXIT injected=$INJ_EXIT restored=$REST_EXIT"
echo "PROVE_TEST_RESULT=$([ "$BASE_EXIT" = 0 ] && [ "$INJ_EXIT" != 0 ] && [ "$REST_EXIT" = 0 ] && echo PASS || echo FAIL)"
