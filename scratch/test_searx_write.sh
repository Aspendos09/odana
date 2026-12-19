#!/bin/bash
# Runs setup_rpi.sh's own "write SearXNG settings" block against a folder the
# user cannot write (as on the Pi). A fake sudo lifts the write bits for one
# command. Expects: the old block fails, the new one writes, keeps the secret
# key and leaves a backup. usage: test_searx_write.sh
set -uo pipefail
SRC=/home/aspendos/claude_zone/ocak/setup_rpi.sh
W=$(mktemp -d); trap 'chmod -R u+w "$W"; rm -rf "$W"' EXIT
mkdir -p "$W/bin" "$W/home/searxng"
cat > "$W/bin/sudo" <<'EOF'
#!/bin/bash
chmod -R u+w "$HOME/searxng"; "$@"; rc=$?; chmod -R a-w "$HOME/searxng"; exit $rc
EOF
chmod +x "$W/bin/sudo"
printf 'server:\n  secret_key: "%s"\nsearch:\n  safe_search: 1\n' "$(printf 'ab%.0s' {1..32})" > "$W/home/searxng/settings.yml"
chmod -R a-w "$W/home/searxng"
{ echo 'set -euo pipefail'; awk '/^SEARX_DIR="\$HOME\/searxng"/{p=1} /^DNS_ARGS=/{if(p) exit} p' "$SRC"; } > "$W/block.sh"
sed 's/^sudo tee "\(.*\)" >\/dev\/null <<EOF/cat > "\1" <<EOF/' "$W/block.sh" > "$W/old.sh"
run() { HOME="$W/home" PATH="$W/bin:$PATH" bash "$1"; }
run "$W/old.sh" 2>&1 | tail -1; echo "old way exit=${PIPESTATUS[0]}"
run "$W/block.sh"; echo "new way exit=$?"
f=$W/home/searxng/settings.yml
grep -c "$(printf 'ab%.0s' {1..32})" "$f"; grep -n "safe_search" "$f" "$f.bak" | sed "s#$W##"
/home/aspendos/claude_zone/odana/.venv/bin/python -c "import yaml,sys; print(sorted(yaml.safe_load(open(sys.argv[1]))))" "$f" 2>&1 | tail -1
