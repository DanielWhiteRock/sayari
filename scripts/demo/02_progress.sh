#!/usr/bin/env bash
# Scenario 2: progress (processed_count / total_tokens) is visible while a document is processed.
source "$(dirname "$0")/lib.sh"
DOC="progress-$RUN_ID"

say "2. Progress visibility: POST the large document and poll its status"
post_document "$DOC" "$DOCS/large.txt" > /dev/null
seen=""; partial=0
while :; do
  S="$(status "$DOC")"
  state="$(echo "$S" | field status)"; done_n="$(echo "$S" | field processed_count)"
  total="$(echo "$S" | field total_tokens)"
  line="$state $done_n/$total"
  [ "$line" != "$seen" ] && echo "  $line" && seen="$line"
  if [ "$state" = "classifying" ] && [ "$total" != "null" ] && [ "$done_n" -gt 0 ] && [ "$done_n" -lt "$total" ]; then
    partial=1
  fi
  [ "$state" = "completed" ] && break
  [ "$state" = "failed" ] && fail "document failed: $S"
  sleep 0.2
done
[ "$partial" = 1 ] || fail "never saw a partial count (0 < processed < total)"
[ "$done_n" = "$total" ] || fail "finished at $done_n/$total"
pass "saw the count grow while classifying and end at $done_n/$total"
