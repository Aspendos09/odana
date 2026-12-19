#!/bin/bash
# Read-only power check of the Raspberry Pi 5: what the adapter negotiated,
# voltage and throttling now, and again under a short 4-core load (15 s).
# usage: pi_power_check.sh USER@HOST
ssh -o BatchMode=yes -o ConnectTimeout=8 "$1" 'bash -s' <<'EOF'
u32() { [ -e "$1" ] && od -An -tu4 --endian=big "$1" | tr -d " "; }
P=/proc/device-tree/chosen/power
echo "model: $(tr -d '\0' < /proc/device-tree/model)   up: $(uptime -p)"
echo "adapter max_current mA: $(u32 $P/max_current)"
echo "usb_max_current_enable: $(u32 $P/usb_max_current_enable)  usb_over_current_detected: $(u32 $P/usb_over_current_detected)"
echo "config: $(grep -hE 'usb_max_current|PSU_MAX|arm_freq|over_voltage' /boot/firmware/config.txt 2>/dev/null | tr '\n' ' ')"
show() {
  echo "$1: $(vcgencmd get_throttled) $(vcgencmd measure_temp) arm=$(vcgencmd measure_clock arm | cut -d= -f2) $(vcgencmd pmic_read_adc EXT5V_V | tr -s ' ')"
  vcgencmd pmic_read_adc | awk '/_A current/{split($2,a,"=");n=$1;sub("_A","",n);c[n]=a[2]+0} /_V volt/{split($2,a,"=");n=$1;sub("_V","",n);v[n]=a[2]+0} END{for(k in c) w+=c[k]*v[k]; printf "   board rails total: %.1f W\n", w}'
}
show "idle"
for i in 1 2 3 4; do timeout 15 sh -c 'while :; do :; done' & done
sleep 12; show "4-core load"; wait
echo "usb devices:"; lsusb | grep -v "root hub"
echo "kernel undervoltage messages this boot:"; (journalctl -k -b --no-pager 2>/dev/null || dmesg) | grep -iE "under.?voltage|voltage norm" | tail -5
echo "kernel undervoltage messages, earlier boots:"; journalctl -k --no-pager 2>/dev/null | grep -ciE "undervoltage detected"
EOF
