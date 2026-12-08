#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
#
# Regression tests for the review-comment parser in
# `.github/workflows/gpt-review-gate.yml` (issue #51).
#
# Extracts the exact `# --- BEGIN REVIEW PARSER ---` .. `# --- END REVIEW PARSER ---`
# block from the workflow file and runs it directly so the test cannot drift from
# the workflow.

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
workflow="$repo_root/.github/workflows/gpt-review-gate.yml"

parser_src="$(awk '
  /# --- BEGIN REVIEW PARSER ---/ { inside = 1; next }
  /# --- END REVIEW PARSER ---/   { inside = 0; exit }
  inside { sub(/^          /, ""); print }
' "$workflow")"

if [ -z "$parser_src" ]; then
  echo "FAIL: could not extract review parser block from $workflow" >&2
  exit 1
fi

# shellcheck disable=SC1090
source <(printf '%s\n' "$parser_src")

if ! declare -F extract_review_rows >/dev/null || ! declare -F match_review_rows >/dev/null || ! declare -F evaluate_reviews >/dev/null; then
  echo "FAIL: extracted parser did not define extract_review_rows and match_review_rows" >&2
  exit 1
fi

pass_count=0
fail_count=0

assert_eq() {
  local label="$1" expected="$2" actual="$3"
  if [ "$expected" = "$actual" ]; then
    pass_count=$((pass_count + 1))
  else
    echo "FAIL [$label]: expected '$expected', got '$actual'" >&2
    fail_count=$((fail_count + 1))
  fi
}

run_json_case() {
  evaluate_reviews "$1" "$3" "$2"
}

head_sha="0fb16594d19a0f1ffb22cb077128635d562fb28b"
allowed='["shinaoka","MartinMikkelsen"]'
us=$'\x1f'

# ---------------------------------------------------------------------------
# 1. Core regression (#51): feed the four rows (valid, empty-sha, "0", "?")
#    directly through match_review_rows against a head starting with "0".
# ---------------------------------------------------------------------------
echo "== Four regression rows (direct row stream) =="
for case_spec in \
  "valid:${head_sha}${us}0${us}0:1:yes:0:0" \
  "empty-sha:${us}0${us}0:0:no::" \
  "zero-sha:0${us}1${us}1:0:no::" \
  "qmark-sha:?${us}?${us}?:0:no::"; do
  IFS=':' read -r name row exp_matches exp_matched exp_crit exp_needs <<< "$case_spec"
  match_review_rows "$head_sha" <<< "$row"
  assert_eq "single/$name/match_count" "$exp_matches" "$match_count"
  assert_eq "single/$name/matched"     "$exp_matched" "$matched"
  assert_eq "single/$name/last_crit"   "$exp_crit"    "$last_crit"
  assert_eq "single/$name/last_needs"  "$exp_needs"   "$last_needs"
  echo "  row=$name -> matched=$matched match_count=$match_count sha=${last_sha:-<none>} crit=${last_crit:-<none>} needs=${last_needs:-<none>}"
done

four_rows=$(printf '%s\n%s\n%s\n%s\n' \
  "${head_sha}${us}0${us}0" \
  "${us}0${us}0" \
  "0${us}1${us}1" \
  "?${us}?${us}?")
match_review_rows "$head_sha" <<< "$four_rows"
assert_eq "four-rows/row_count"   "4"          "$row_count"
assert_eq "four-rows/match_count" "1"          "$match_count"
assert_eq "four-rows/matched"     "yes"        "$matched"
assert_eq "four-rows/last_sha"    "$head_sha"  "$last_sha"
assert_eq "four-rows/last_crit"   "0"          "$last_crit"
assert_eq "four-rows/last_needs"  "0"          "$last_needs"
echo "  combined(4 rows) -> row_count=$row_count match_count=$match_count matched=$matched crit=$last_crit needs=$last_needs"

# ---------------------------------------------------------------------------
# 2. End-to-end JSON extraction for the same four shapes.
# ---------------------------------------------------------------------------
echo "== End-to-end JSON extraction (four comment shapes) =="
pages_four=$(jq -n --arg head "$head_sha" '[[
  {
    "user": {"login": "shinaoka"},
    "body": ("gpt-6.1-sol adversarial review\nReviewed head: `" + $head + "`\nCRITICAL: 0\nNEEDS_CHANGES: 0\n")
  },
  {
    "user": {"login": "shinaoka"},
    "body": ("gpt-6.1-sol adversarial review\nReviewed head: " + $head + "\nCRITICAL: 0\nNEEDS_CHANGES: 0\n")
  },
  {
    "user": {"login": "shinaoka"},
    "body": "gpt-6.1-sol adversarial review\nReviewed head: `0`\nCRITICAL: 1\nNEEDS_CHANGES: 1\n"
  },
  {
    "user": {"login": "shinaoka"},
    "body": "gpt-6.1-sol adversarial review\nReviewed head: `?`\n"
  }
]]')
run_json_case "$head_sha" "$allowed" "$pages_four"
assert_eq "json-four/row_count"   "4"         "$row_count"
assert_eq "json-four/match_count" "1"         "$match_count"
assert_eq "json-four/matched"     "yes"       "$matched"
assert_eq "json-four/last_sha"    "$head_sha" "$last_sha"
assert_eq "json-four/last_crit"   "0"         "$last_crit"
assert_eq "json-four/last_needs"  "0"         "$last_needs"

# The separator the real extract_review_rows emits must be byte 0x1f (octal 037),
# so a broken join() fails here instead of silently yielding match_count=0.
raw_rows=$(extract_review_rows "$pages_four" "$allowed")
first_row=$(printf '%s\n' "$raw_rows" | head -n 1)
assert_eq "sep/first-row" "${head_sha}${us}0${us}0" "$first_row"
assert_eq "sep/count" "2" "$(printf '%s' "$first_row" | tr -cd "$us" | wc -c | tr -d ' ')"
assert_eq "sep/od" "037 037" "$(printf '%s' "$first_row" | od -An -c | grep -o '037' | tr '\n' ' ' | sed 's/ $//')"

# ---------------------------------------------------------------------------
# 3. Line-anchored marker rejects mid-line quotes and blockquotes.
# ---------------------------------------------------------------------------
echo "== Line-anchored marker =="
pages_quoted=$(jq -n --arg head "$head_sha" '[[
  {
    "user": {"login": "shinaoka"},
    "body": ("- review APPROVE (`gpt-6.1-sol adversarial review`, Reviewed head: `" + $head + "`)\nCRITICAL: 0\nNEEDS_CHANGES: 0\n")
  },
  {
    "user": {"login": "shinaoka"},
    "body": ("> gpt-6.1-sol adversarial review\nReviewed head: `" + $head + "`\nCRITICAL: 0\nNEEDS_CHANGES: 0\n")
  },
  {
    "user": {"login": "shinaoka"},
    "body": ("Quoting `<!-- gpt-6.1-sol adversarial review -->` mid-line\nReviewed head: `" + $head + "`\nCRITICAL: 0\nNEEDS_CHANGES: 0\n")
  }
]]')
run_json_case "$head_sha" "$allowed" "$pages_quoted"
assert_eq "quoted/row_count"   "0"  "$row_count"
assert_eq "quoted/match_count" "0"  "$match_count"
assert_eq "quoted/matched"     "no" "$matched"

# ---------------------------------------------------------------------------
# 4. Automated gpt_review.sh HTML comment header, CRLF, short SHA, `none` -> 0.
# ---------------------------------------------------------------------------
echo "== Automated HTML header, CRLF, short SHA, none -> 0 =="
pages_html=$(jq -n '[[
  {
    "user": {"login": "MartinMikkelsen"},
    "body": "<!-- gpt-6.1-sol adversarial review; answered by openai/gpt-6.1-sol -->\r\nCRITICAL: none\r\nNEEDS_CHANGES: none\r\n_Reviewed head: `0fb16594`_\r\n"
  }
]]')
run_json_case "$head_sha" "$allowed" "$pages_html"
assert_eq "html-none/row_count"   "1"        "$row_count"
assert_eq "html-none/match_count" "1"        "$match_count"
assert_eq "html-none/matched"     "yes"      "$matched"
assert_eq "html-none/last_sha"    "0fb16594" "$last_sha"
assert_eq "html-none/last_crit"   "0"        "$last_crit"
assert_eq "html-none/last_needs"  "0"        "$last_needs"

# ---------------------------------------------------------------------------
# 5. Missing or non-numeric counts fail closed as `?` (never `0`).
# ---------------------------------------------------------------------------
echo "== Missing and non-numeric counts fail closed =="
pages_missing=$(jq -n --arg head "$head_sha" '[[
  {
    "user": {"login": "shinaoka"},
    "body": ("gpt-6.1-sol adversarial review\nReviewed head: `" + $head + "`\nCRITICAL: 0\n")
  }
]]')
run_json_case "$head_sha" "$allowed" "$pages_missing"
assert_eq "missing/matched"    "yes" "$matched"
assert_eq "missing/last_crit"  "0"   "$last_crit"
assert_eq "missing/last_needs" "?"   "$last_needs"

pages_nonnum=$(jq -n --arg head "$head_sha" '[[
  {
    "user": {"login": "shinaoka"},
    "body": ("gpt-6.1-sol adversarial review\nReviewed head: `" + $head + "`\nCRITICAL: abc\nNEEDS_CHANGES: 0.5\n")
  }
]]')
run_json_case "$head_sha" "$allowed" "$pages_nonnum"
assert_eq "nonnum/matched"    "yes" "$matched"
assert_eq "nonnum/last_crit"  "?"   "$last_crit"
assert_eq "nonnum/last_needs" "?"   "$last_needs"

# ---------------------------------------------------------------------------
# 6. Untrusted reviewer, glob metacharacters, last-review-wins, empty/null body.
# ---------------------------------------------------------------------------
echo "== Untrusted reviewer, glob rejection, last-review-wins, null body =="
pages_untrusted=$(jq -n --arg head "$head_sha" '[[
  {
    "user": {"login": "someone-else"},
    "body": ("gpt-6.1-sol adversarial review\nReviewed head: `" + $head + "`\nCRITICAL: 0\nNEEDS_CHANGES: 0\n")
  },
  {
    "user": {"login": "shinaoka"},
    "body": null
  }
]]')
run_json_case "$head_sha" "$allowed" "$pages_untrusted"
assert_eq "untrusted/row_count" "0"  "$row_count"
assert_eq "untrusted/matched"   "no" "$matched"

glob_rows=$(printf '%s\n%s\n%s\n%s\n' \
  "*${us}0${us}0" \
  "[0-9a-f]*${us}0${us}0" \
  "0fb1659?${us}0${us}0" \
  "0fb165${us}0${us}0")
match_review_rows "$head_sha" <<< "$glob_rows"
assert_eq "globs/row_count"   "4"  "$row_count"
assert_eq "globs/match_count" "0"  "$match_count"
assert_eq "globs/matched"     "no" "$matched"

pages_override=$(jq -n --arg head "$head_sha" '[[
  {
    "user": {"login": "shinaoka"},
    "body": ("gpt-6.1-sol adversarial review\nReviewed head: `" + $head + "`\nCRITICAL: 0\nNEEDS_CHANGES: 0\n")
  },
  {
    "user": {"login": "shinaoka"},
    "body": ("gpt-6.1-sol adversarial review\nReviewed head: `" + $head + "`\nCRITICAL: 0\nNEEDS_CHANGES: 1\n")
  }
]]')
run_json_case "$head_sha" "$allowed" "$pages_override"
assert_eq "last-wins/match_count" "2"   "$match_count"
assert_eq "last-wins/matched"     "yes" "$matched"
assert_eq "last-wins/last_crit"   "0"   "$last_crit"
assert_eq "last-wins/last_needs"  "1"   "$last_needs"

if [ "$fail_count" -ne 0 ]; then
  echo "FAILED: $fail_count assertion(s) failed ($pass_count passed)" >&2
  exit 1
fi
echo "OK: all $pass_count assertions passed"
