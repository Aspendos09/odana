#!/bin/bash
# RAM (PSS) and CPU of OpenCode's background service while idle, apart from the
# test runs' own servers; what else uses memory in WSL; how the service is run.
B=$HOME/.opencode/bin/opencode
$B service status
pid=$(ss -ltnp 2>/dev/null | grep ':49374 ' | grep -oP 'pid=\K\d+' | head -1)
echo "service pid=$pid: $(tr '\0' ' ' < /proc/$pid/cmdline)"
echo "parent: $(ps -o ppid= -p $pid | xargs ps -o pid,comm -p | tail -1)  started: $(ps -o lstart= -p $pid)"
ticks() { awk '{print $14+$15}' /proc/$pid/stat; }
a=$(ticks); sleep 20; b=$(ticks)
awk '/^Pss:/{p=$2} /^Private_Dirty/{d=$2} /^Swap:/{s=$2} END{printf "PSS %.0f MB, private dirty %.0f MB, swap %.0f MB\n", p/1024, d/1024, s/1024}' /proc/$pid/smaps_rollup
echo "cpu over 20 s: $(( (b-a)*100/20/$(getconf CLK_TCK) )) %"
$B service --help 2>&1 | sed -n '/SUBCOMMANDS/,$p'
echo "--- WSL"; free -m | head -2; ps -eo pid,rss,comm --sort=-rss | head -8
echo "systemd: $(ps -p 1 -o comm=)   linger: $(loginctl show-user "$USER" -p Linger 2>/dev/null)"; cat /etc/wsl.conf
EOF_=1
