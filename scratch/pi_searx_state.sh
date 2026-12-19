#!/bin/bash
# Read-only: the Pi's safe-search services, the SearXNG container and who owns
# its config. Prints no secret. usage: pi_searx_state.sh USER@HOST
ssh -o BatchMode=yes -o ConnectTimeout=8 "$1" 'bash -s' <<'EOF'
id
ls -lan ~/searxng 2>&1
echo "readable: $([ -r ~/searxng/settings.yml ] && echo yes || echo no)  size: $(stat -c %s ~/searxng/settings.yml 2>/dev/null)"
grep -nE "safe_search|proxies|http://|limiter|formats|- json|method" ~/searxng/settings.yml 2>/dev/null | grep -vi secret
for s in llama-swap egress-proxy safe-search-proxy embed-failover docker; do echo "$s: $(systemctl is-active $s) since $(systemctl show -p ActiveEnterTimestamp --value $s)"; done
docker ps -a --format '{{.Names}} | {{.Status}} | {{.Image}} | {{.Ports}}' 2>&1 | head
echo "8890: $(curl -s -m 5 http://127.0.0.1:8890/health)"
for p in 8888 8890; do echo "search $p: $(curl -s -m 15 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$p/search?q=kedi&format=json")"; done
ls -la /etc/systemd/system/safe-search-proxy.service /etc/systemd/system/egress-proxy.service
EOF
