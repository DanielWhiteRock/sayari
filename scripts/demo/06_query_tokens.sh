#!/usr/bin/env bash
# Scenario 6: query tokens by classification, by page, across documents, and see an LLM trace.
source "$(dirname "$0")/lib.sh"
DOC="query-$RUN_ID"

say "6. Query tokens: process the small document and query it"
post_document "$DOC" "$DOCS/small.txt" > /dev/null
wait_for_status "$DOC" completed

echo "GET /documents/$DOC/tokens?classification=PERSON"
people="$(curl -sS "$API/documents/$DOC/tokens?classification=PERSON")"; echo "$people"
echo "$people" | grep -q '"text":"John Smith"' || fail "John Smith is not classified PERSON"

echo "GET /documents/$DOC/tokens?classification=COMPANY"
curl -sS "$API/documents/$DOC/tokens?classification=COMPANY" | grep -q '"text":"Acme Corp"' || fail "Acme Corp is not COMPANY"
echo "GET /documents/$DOC/tokens?classification=ADDRESS"
address="$(curl -sS "$API/documents/$DOC/tokens?classification=ADDRESS")"
echo "$address" | grep -q '"text":"123 Main St"' || fail "123 Main St is not ADDRESS"

echo "GET /tokens?classification=PERSON  (across documents)"
across="$(curl -sS "$API/tokens?classification=PERSON&limit=5")"
echo "  total across documents: $(echo "$across" | field total)"
echo "$across" | grep -q '"document_id"' || fail "cross-document query has no document_id"

token="$(echo "$address" | field id)"
echo "GET /tokens/$token/trace  (the LLM call behind '123 Main St')"
trace="$(curl -sS "$API/tokens/$token/trace")"
echo "$trace" | cut -c1-400; echo "..."
echo "$trace" | grep -q '"request"' || fail "the trace has no request"
bad="$(curl -sS -o /dev/null -w '%{http_code}' "$API/documents/$DOC/tokens?classification=ROBOT")"
[ "$bad" = "422" ] || fail "an invalid classification should be rejected with 422, got $bad"
pass "John Smith=PERSON, Acme Corp=COMPANY, 123 Main St=ADDRESS; trace and cross-document query work"
