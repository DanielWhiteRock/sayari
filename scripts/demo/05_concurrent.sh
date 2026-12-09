#!/usr/bin/env bash
# Scenario 5: three documents at once, processed concurrently and kept apart.
source "$(dirname "$0")/lib.sh"

say "5. Concurrent documents: POST three documents at the same moment"
for n in a b c; do post_document "conc-$n-$RUN_ID" "$DOCS/large.txt" > /dev/null & done
wait
both=0
for _ in $(seq 1 600); do
  active=0; finished=0
  for n in a b c; do
    S="$(status "conc-$n-$RUN_ID")"
    [ "$(echo "$S" | stage_field classification status)" = "running" ] && active=$((active + 1))
    [ "$(echo "$S" | field status)" = "completed" ] && finished=$((finished + 1))
  done
  [ "$active" -gt "$both" ] && both="$active" && echo "  $active classification workers running at once"
  [ "$finished" = 3 ] && break
  sleep 0.2
done
[ "$finished" = 3 ] || fail "not all three documents completed"
[ "$both" -ge 2 ] || fail "never saw two documents being classified at the same time"
expected=""
for n in a b c; do
  S="$(status "conc-$n-$RUN_ID")"
  total="$(echo "$S" | field total_tokens)"; done_n="$(echo "$S" | field processed_count)"
  listed="$(count_tokens "conc-$n-$RUN_ID")"
  echo "  conc-$n: $done_n/$total, $listed tokens stored"
  [ "$done_n" = "$total" ] && [ "$listed" = "$total" ] || fail "conc-$n is inconsistent"
  [ -z "$expected" ] && expected="$total"
  [ "$total" = "$expected" ] || fail "same text gave different token counts"
done
pass "three documents completed, up to $both classified at once, each with its own $expected tokens"
