#!/usr/bin/env bash
# Scenario 3: kill the classification worker mid-way; it resumes with only the remaining tokens.
source "$(dirname "$0")/lib.sh"
DOC="kill-$RUN_ID"

say "3. Partial rerun: POST the large document, kill its classification worker mid-way"
post_document "$DOC" "$DOCS/large.txt" > /dev/null
total=null; done_n=0
for _ in $(seq 1 600); do
  S="$(status "$DOC")"
  total="$(echo "$S" | field total_tokens)"; done_n="$(echo "$S" | field processed_count)"
  running="$(echo "$S" | stage_field classification status)"
  [ "$running" = "running" ] && [ "$done_n" -gt 0 ] && [ "$done_n" -lt "$total" ] && break
  [ "$(echo "$S" | field status)" = "completed" ] && fail "finished before it could be killed; set STUB_DELAY_MS=400 or use the real LLM"
  sleep 0.1
done
docker compose exec -T orchestrator pkill -9 -f "worker classify" || fail "no classification worker to kill"
sleep 0.3
before="$(count_tokens "$DOC" status=classified)"
echo "  killed the worker at $before/$total classified"
echo "  status now: $(status "$DOC" | field status), waiting for the lease to expire and a new worker to resume"

wait_for_status "$DOC" completed
FINAL="$(status "$DOC")"; echo "$FINAL"
attempts_c="$(echo "$FINAL" | stage_field classification attempts)"
attempts_e="$(echo "$FINAL" | stage_field extraction attempts)"
processed="$(echo "$FINAL" | field processed_count)"
[ "$before" -gt 0 ] && [ "$before" -lt "$total" ] || fail "kill did not land mid-way ($before/$total)"
[ "$attempts_c" = "2" ] || fail "classification should have run twice, ran $attempts_c"
[ "$attempts_e" = "1" ] || fail "extraction should have run once, ran $attempts_e"
[ "$processed" = "$total" ] || fail "finished at $processed/$total"
pass "resumed from $before/$total: classification attempts=2, extraction attempts=1 (not redone), $processed/$total done"
