#!/usr/bin/env bash
# Run on the workstation, not a cluster. Blocks until a managed job changes status or prints a
# new evaluation/result/error line, or until the time is up; then prints a digest. Read-only.
#   cloud/watch_jobs.sh [max seconds] [first job id]
# State (fetched logs, last-seen signature) is kept in $TTT_MONITOR_DIR (default ~/.cache/ttt-monitor).
D="${TTT_MONITOR_DIR:-$HOME/.cache/ttt-monitor}"; mkdir -p "$D"
max="${1:-570}"; first="${2:-395}"; began=$(date +%s)
EVENTS='\[eval after step|COLLECT_DONE|PREFLIGHT_OK|^collected |^EXPERT |RUN_DONE|TRAINING FAILED|EVALUATION FAILED|RESOURCE_EXHAUSTED|Killed|Traceback|Resuming |Best development|^final \(|colour sweep|blank images|is not in the bucket|Policy server'
clean() { tr '\r' '\n' | sed 's/\x1b\[[0-9;]*m//g; s/^([^)]*) //' | grep -v "^$\|robosuite WARNING\|(setup pid"; }
snapshot() {
  timeout 60 sky jobs queue 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | awk -v f="$first" '$1 ~ /^[0-9]+$/ && $1 >= f' >"$D/queue"
  : >"$D/signature"
  while read -r line; do
    id=$(echo "$line" | awk '{print $1}'); name=$(echo "$line" | awk '{print $3}')
    status=$(echo "$line" | grep -o "RUNNING\|FAILED[_A-Z]*\|SUCCEEDED\|RECOVERING\|CANCELLED\|CANCELLING\|STARTING\|PENDING\|SUBMITTED" | head -1)
    case "$status" in RUNNING|SUCCEEDED|FAILED*) timeout 120 sky jobs logs "$id" --no-follow 2>&1 | clean >"$D/log_$id.new" && [ -s "$D/log_$id.new" ] && mv "$D/log_$id.new" "$D/log_$id";; esac
    events=$(grep -cE "$EVENTS" "$D/log_$id" 2>/dev/null); events="${events:-0}"
    step=$(grep -E "^Step [0-9]+:" "$D/log_$id" 2>/dev/null | tail -1)
    [ "$step" != "$(cat "$D/step_$id" 2>/dev/null)" ] && { echo "$step" >"$D/step_$id"; date +%s >"$D/step_time_$id"; }
    echo "$id $name $status events=$events" >>"$D/signature"
  done <"$D/queue"
}
while true; do
  snapshot
  if [ -s "$D/signature" ] && ! cmp -s "$D/signature" "$D/signature.seen"; then changed=1; break; fi
  [ $(( $(date +%s) - began + 120 )) -ge "$max" ] && { changed=0; break; }
  sleep 120
done
[ -s "$D/signature" ] && cp "$D/signature" "$D/signature.seen"
echo "=== $(date -u +%FT%TZ)  $([ "$changed" = 1 ] && echo CHANGED || echo "no change in ${max}s") ==="
[ -s "$D/queue" ] || echo "(the job queue could not be read; the API server may be unreachable)"
cut -c1-150 "$D/queue"
while read -r id name status rest; do
  echo "--- $id $name $status"
  if [ -s "$D/step_$id" ]; then echo "latest: $(cat "$D/step_$id")  (first seen $(( ($(date +%s) - $(cat "$D/step_time_$id")) / 60 )) min ago)"; fi
  if [ "$changed" = 1 ] && [ -f "$D/log_$id" ]; then
    # the newest evaluation table (all lines sharing the last "[eval after step N]" prefix) and other events
    last=$(grep -oE "^\[eval after step [0-9]+\]" "$D/log_$id" | tail -1)
    [ -n "$last" ] && grep -F "$last" "$D/log_$id" | cut -c1-700
    grep -E "$EVENTS" "$D/log_$id" | grep -v "^\[eval after step" | tail -12 | cut -c1-400
    case "$status" in FAILED*) echo "... last lines:"; tail -25 "$D/log_$id" | cut -c1-300;; esac
  fi
done <"$D/signature"
