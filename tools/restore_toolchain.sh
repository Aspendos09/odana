#!/usr/bin/env bash
# Restores the build tools of CLAUDE.md "Toolchain" under ~/.local/opt:
# Zig 0.17.1 (ziglang.org) and glslang 16.7.0 (KhronosGroup release), each
# checked against its published SHA256 before it is unpacked. Existing
# installations are left alone. Run as the normal user.
set -euo pipefail
opt="$HOME/.local/opt"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$opt"

# get URL SHA256 FILE: downloads into $tmp and verifies.
get() {
  curl -fsSL --retry 5 -o "$tmp/$3" "$1"
  echo "$2  $tmp/$3" | sha256sum -c -
}

zig_dir="$opt/zig-x86_64-linux-0.17.1"
if [ ! -x "$zig_dir/zig" ]; then
  get https://ziglang.org/download/0.17.1/zig-x86_64-linux-0.17.1.tar.xz \
    3581863e3cbcfd0fce0efc682ce7e9e93da96668a977791d356a26d2a7e9b17a zig.tar.xz
  tar -xJf "$tmp/zig.tar.xz" -C "$opt"
fi

gl_dir="$opt/glslang-16.7.0"
if [ ! -x "$gl_dir/bin/glslangValidator" ]; then
  get https://github.com/KhronosGroup/glslang/releases/download/16.7.0/glslang-16.7.0-linux-x86_64-release.tar.gz \
    d0b5b4e5c49555481787cbe609dc1852e5b3c2c077d2ff2c1c1286f2d8697b9c glslang.tar.gz
  mkdir -p "$tmp/gl" "$gl_dir"
  tar -xzf "$tmp/glslang.tar.gz" -C "$tmp/gl"
  bin="$(find "$tmp/gl" -type d -name bin | head -1)"
  cp -a "$(dirname "$bin")/." "$gl_dir/"
  [ -e "$gl_dir/bin/glslangValidator" ] || ln -s glslang "$gl_dir/bin/glslangValidator"
fi
"$zig_dir/zig" version
"$gl_dir/bin/glslangValidator" --version | head -1
