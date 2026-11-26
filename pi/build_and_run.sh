#!/bin/sh
# Build both models and run the latency test on ONE core (the ESP32 kernel is single-threaded).
set -e
gcc -O2 -DMODEL_A -o bench_A pi_bench.c
gcc -O2 -DMODEL_B -o bench_B pi_bench.c
echo "--- governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)  freq: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>/dev/null) kHz"
for r in 1 2 3; do
  taskset -c 2 ./bench_A 300
  taskset -c 2 ./bench_B 100
done
vcgencmd get_throttled 2>/dev/null || sudo vcgencmd get_throttled
