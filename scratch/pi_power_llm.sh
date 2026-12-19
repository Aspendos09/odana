#!/bin/bash
# The Pi's voltage, clock and temperature while its own LLM answers (about a
# minute), sampled every 4 s. Changes no setting. usage: pi_power_llm.sh USER@HOST
ssh -o BatchMode=yes -o ConnectTimeout=8 "$1" 'bash -s' <<'EOF'
ask() {
  curl -s -m 150 http://127.0.0.1:8088/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"qwen3.5-4b","max_tokens":260,"messages":[{"role":"user","content":"Raspberry Pi nedir, ayrıntılı anlat."}]}' \
    | grep -oE '"predicted_per_second":[0-9.]+|"prompt_per_second":[0-9.]+'
}
ask > /tmp/pi_llm_speed.txt & job=$!
while kill -0 $job 2>/dev/null; do
  echo "$(vcgencmd get_throttled) $(vcgencmd measure_temp) arm=$(( $(vcgencmd measure_clock arm | cut -d= -f2) / 1000000 ))MHz $(vcgencmd pmic_read_adc EXT5V_V | grep -oE '[0-9.]+V')"
  sleep 4
done
cat /tmp/pi_llm_speed.txt; rm -f /tmp/pi_llm_speed.txt
echo "fan: $(cat /sys/class/hwmon/hwmon*/fan1_input 2>/dev/null | head -1) rpm"
echo "disks: $(lsblk -dno NAME,SIZE,TRAN,MODEL | tr '\n' ';')"
for d in /sys/class/typec/port*; do [ -e "$d" ] && echo "$d $(cat $d/power_operation_mode 2>/dev/null)"; done
EOF
