#!/bin/bash
# Raspberry Pi power test using the SAME benchmark binary as the thesis latency table (bench_B).
# Phases: IDLE (sleeping), then SINGLE (one core, bench_B run back to back). Usage: ./pi_power.sh IDLE_S BUSY_S GAP_S
IDLE=${1:-300}; BUSY=${2:-300}; GAP=${3:-30}
cd "$(dirname "$0")"
now() { date +%s%3N; }
echo "Raspberry Pi power test, model B: idle $IDLE s, busy $BUSY s, gap $GAP s"
for ph in IDLE SINGLE; do
  for ((s = GAP; s > 0; s--)); do
    if (( s % 5 == 0 )); then echo "  next phase starts in $s s"; fi
    sleep 1
  done
  t0=$(now); n=0; bad=0
  echo "POWER phase=$ph workers=0 START (read meter now)"
  if [ "$ph" = IDLE ]; then
    sleep "$IDLE"
  else
    end=$((t0 + BUSY * 1000))
    while [ "$(now)" -lt "$end" ]; do
      out=$(taskset -c "${CPU:-2}" ./bench_B 300)
      m=$(echo "$out" | sed -n 's/.*golden mismatches \([0-9]*\).*/\1/p')
      bad=$((bad + ${m:-1})); n=$((n + 300))
    done
  fi
  t1=$(now)
  echo "POWER phase=$ph workers=0 END (read meter now) | elapsed $((t1 - t0)) ms | inferences $n | errors $bad"
done
echo "POWER test done"
