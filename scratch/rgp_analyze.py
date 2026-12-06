"""Decodes and summarizes RGP captures (.rgp / AMD RDF) using scratch/rgp_chunks.py.

Decodes:
- SystemInfo, TraceConfig, TraceProcessInfo, SpmSession timestamps & implied GPU clock
- DerivedSpmCtr cache hierarchy (ICache, Scalar, L0, L1, L2) totals, bandwidths,
  active/idle fraction, idle gaps, and a 20-bucket timeline
- SpmCounterData raw block/event counts
- CodeObject ELF .note (AMDGPU PAL msgpack) per-pipeline VGPR, SGPR, LDS, scratch,
  wavefront size, and theoretical RDNA2 waves/SIMD32

Usage:
  .venv/bin/python -I scratch/rgp_analyze.py /mnt/e/odana_tmp/rgp/inkling_fast.rgp
"""

import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scratch.rgp_chunks import chunks  # noqa: E402


def decode_msgpack(buf: bytes, pos: int = 0):
    b = buf[pos]
    pos += 1
    if b <= 0x7F:
        return b, pos
    if b >= 0xE0:
        return b - 256, pos
    if 0x80 <= b <= 0x8F:
        d = {}
        for _ in range(b & 0xF):
            k, pos = decode_msgpack(buf, pos)
            v, pos = decode_msgpack(buf, pos)
            d[k] = v
        return d, pos
    if 0x90 <= b <= 0x9F:
        lst = []
        for _ in range(b & 0xF):
            v, pos = decode_msgpack(buf, pos)
            lst.append(v)
        return lst, pos
    if 0xA0 <= b <= 0xBF:
        n = b & 0x1F
        return buf[pos : pos + n].decode("utf-8", "replace"), pos + n
    if b == 0xC0:
        return None, pos
    if b == 0xC2:
        return False, pos
    if b == 0xC3:
        return True, pos
    if b in (0xC4, 0xC5, 0xC6):
        sz = {0xC4: 1, 0xC5: 2, 0xC6: 4}[b]
        n = int.from_bytes(buf[pos : pos + sz], "big")
        return buf[pos + sz : pos + sz + n], pos + sz + n
    if b == 0xCA:
        return struct.unpack_from(">f", buf, pos)[0], pos + 4
    if b == 0xCB:
        return struct.unpack_from(">d", buf, pos)[0], pos + 8
    if b in (0xCC, 0xCD, 0xCE, 0xCF):
        sz = {0xCC: 1, 0xCD: 2, 0xCE: 4, 0xCF: 8}[b]
        return int.from_bytes(buf[pos : pos + sz], "big"), pos + sz
    if b in (0xD0, 0xD1, 0xD2, 0xD3):
        sz = {0xD0: 1, 0xD1: 2, 0xD2: 4, 0xD3: 8}[b]
        return int.from_bytes(buf[pos : pos + sz], "big", signed=True), pos + sz
    if b in (0xD9, 0xDA, 0xDB):
        sz = {0xD9: 1, 0xDA: 2, 0xDB: 4}[b]
        n = int.from_bytes(buf[pos : pos + sz], "big")
        return buf[pos + sz : pos + sz + n].decode("utf-8", "replace"), pos + sz + n
    if b in (0xDC, 0xDD):
        sz = 2 if b == 0xDC else 4
        n = int.from_bytes(buf[pos : pos + sz], "big")
        pos += sz
        lst = []
        for _ in range(n):
            v, pos = decode_msgpack(buf, pos)
            lst.append(v)
        return lst, pos
    if b in (0xDE, 0xDF):
        sz = 2 if b == 0xDE else 4
        n = int.from_bytes(buf[pos : pos + sz], "big")
        pos += sz
        d = {}
        for _ in range(n):
            k, pos = decode_msgpack(buf, pos)
            v, pos = decode_msgpack(buf, pos)
            d[k] = v
        return d, pos
    raise ValueError(f"Unsupported msgpack tag {hex(b)} at {pos - 1}")


def parse_code_object(co: bytes):
    e_shoff = struct.unpack_from("<Q", co, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", co, 58)
    sh_str_off, sh_str_size = struct.unpack_from(
        "<QQ", co, e_shoff + e_shstrndx * e_shentsize + 24
    )
    shstr = co[sh_str_off : sh_str_off + sh_str_size]
    text_sz = 0
    note_bytes = b""
    for s in range(e_shnum):
        off = e_shoff + s * e_shentsize
        sh_name, _, _, _, sh_offset, sh_size = struct.unpack_from("<IIQQQQ", co, off)
        sname = shstr[sh_name : shstr.find(b"\0", sh_name)].decode(errors="replace")
        if sname == ".text":
            text_sz = sh_size
        elif sname == ".note":
            note_bytes = co[sh_offset : sh_offset + sh_size]
    p = 0
    while p + 12 <= len(note_bytes):
        n_namesz, n_descsz, n_type = struct.unpack_from("<3I", note_bytes, p)
        p += 12
        name = note_bytes[p : p + n_namesz].rstrip(b"\0")
        p += (n_namesz + 3) & ~3
        desc = note_bytes[p : p + n_descsz]
        p += (n_descsz + 3) & ~3
        if name == b"AMDGPU" and n_type == 32:
            meta, _ = decode_msgpack(desc, 0)
            return text_sz, meta
    return text_sz, {}


def analyze(path: str) -> None:
    by_name = {}
    for name, comp, ver, hdr, body in chunks(path):
        by_name.setdefault(name, []).append((comp, ver, hdr, body))

    print(f"=== {path} ===")
    if "TraceProcessInfo" in by_name:
        proc = by_name["TraceProcessInfo"][0][3].split(b"\0", 1)
        print("Process:", by_name["TraceProcessInfo"][0][3].decode("utf-8", "ignore"))
    if "SystemInfo" in by_name:
        si = json.loads(by_name["SystemInfo"][0][3].split(b"\0", 1)[0])
        gpu = si["gpus"][0]
        counter_hz = gpu["asic"]["gpuCounterFreq"]
        print(
            f"GPU: {gpu['name']} ({gpu['asic']['numCus']} CUs, "
            f"max clock {gpu['asic']['engineClockHz']['max']/1e6:.0f} MHz, "
            f"VRAM BW {gpu['memory']['bandwidthBytesPerSec']/1e9:.0f} GB/s)"
        )
    else:
        counter_hz = 100_000_000

    if "TraceConfig" in by_name:
        tc = json.loads(by_name["TraceConfig"][0][3].split(b"\0", 1)[0])
        ctrl = tc.get("controller", {})
        print("Capture controller:", ctrl)

    ss = struct.unpack(f"<{len(by_name['SpmSession'][0][3]) // 8}Q", by_name["SpmSession"][0][3])
    n_samples = len(ss)
    dt_s = (ss[-1] - ss[0]) / counter_hz
    deltas = sorted(ss[i + 1] - ss[i] for i in range(n_samples - 1))
    med_delta = deltas[len(deltas) // 2]
    spm_period_cycles = struct.unpack("<5I", by_name["SpmSession"][0][2])[2]
    implied_mhz = (spm_period_cycles / (med_delta / counter_hz)) / 1e6
    print(
        f"SPM span: {dt_s*1000:.2f} ms ({n_samples} samples, interval {spm_period_cycles} cycles, "
        f"median clock {implied_mhz:.1f} MHz)"
    )

    if "DerivedSpmCtr" in by_name:
        ctrs = {}
        for _, _, hdr, body in by_name["DerivedSpmCtr"]:
            _, idx, dtype, unit, nlen, dlen = struct.unpack("<6I", hdr)
            name = body[len(body) - nlen - dlen : len(body) - dlen].decode()
            vals = struct.unpack_from(f"<{n_samples}d", body, 0)
            ctrs[idx] = (dtype, name, vals)

        print("\n=== Cache Hierarchy (DerivedSpmCtr) ===")
        groups = [
            ("ICache (64B)", 1, 2, 3, 64),
            ("Scalar (64B)", 5, 6, 7, 64),
            ("L0 (128B)", 9, 10, 12, 128),
            ("L1 (128B)", 14, 15, 16, 128),
            ("L2 (128B)", 18, 19, 20, 128),
        ]
        for label, r_i, h_i, m_i, line_bytes in groups:
            s_req = sum(ctrs[r_i][2])
            s_hit = sum(ctrs[h_i][2])
            s_miss = sum(ctrs[m_i][2])
            hit_pct = 100.0 * s_hit / s_req if s_req else 0.0
            req_gb = s_req * line_bytes / dt_s / 1e9
            miss_gb = s_miss * line_bytes / dt_s / 1e9
            print(
                f"  {label:<14} hit={hit_pct:5.2f}%  req={s_req:>13,.0f} ({req_gb:7.1f} GB/s)"
                f"  miss={s_miss:>12,.0f} ({miss_gb:6.1f} GB/s)"
            )

        l0_req = ctrs[9][2]
        l2_req = ctrs[18][2]
        l2_miss = ctrs[20][2]
        active = sum(1 for v in l0_req if v > 0)
        print(f"\nActive samples (L0_req > 0): {active}/{n_samples} ({100*active/n_samples:.1f}%)")
        print(f"Total L2 miss traffic: {sum(l2_miss)*128/1e6:.1f} MB ({sum(l2_miss)*128/dt_s/1e9:.1f} GB/s avg)")

        print("\n=== 20-Bucket Timeline ===")
        b = n_samples // 20
        for k in range(20):
            s0, s1 = k * b, (k + 1) * b
            act = 100.0 * sum(1 for v in l0_req[s0:s1] if v > 0) / (s1 - s0)
            seg_s = (ss[s1 - 1] - ss[s0]) / counter_hz
            l0_gb = sum(l0_req[s0:s1]) * 128 / seg_s / 1e9
            l2m_gb = sum(l2_miss[s0:s1]) * 128 / seg_s / 1e9
            t_ms = (ss[s0] - ss[0]) / counter_hz * 1000.0
            print(f"  t={t_ms:5.2f}ms  act={act:5.1f}%  L0_req={l0_gb:7.1f} GB/s  L2_miss={l2m_gb:5.1f} GB/s")

    print("\n=== CodeObject ELF Summary ===")
    rows = []
    for idx, (_, _, _, body) in enumerate(by_name.get("CodeObject", [])):
        tsz, meta = parse_code_object(body)
        for pipe in meta.get("amdpal.pipelines", []):
            cs = pipe.get(".hardware_stages", {}).get(".cs", {})
            vgpr = cs.get(".vgpr_count", 0)
            sgpr = cs.get(".sgpr_count", 0)
            lds = cs.get(".lds_size", 0)
            scratch = cs.get(".scratch_memory_size", 0)
            wsize = cs.get(".wavefront_size", 0)
            rnd = ((vgpr + 7) // 8) * 8 if vgpr else 8
            waves = min(16, 1024 // rnd) if wsize == 32 else min(8, 512 // rnd)
            rows.append((vgpr, scratch, lds, sgpr, wsize, waves, tsz, idx))

    rows.sort(reverse=True)
    w32 = sum(1 for r in rows if r[4] == 32)
    w64 = sum(1 for r in rows if r[4] == 64)
    spills = sum(1 for r in rows if r[1] > 0)
    print(f"Pipelines: {len(rows)} total (wave32={w32}, wave64={w64}, scratch_spills={spills})")
    print("Top 20 by VGPR:")
    for vgpr, scratch, lds, sgpr, wsize, waves, tsz, idx in rows[:20]:
        print(
            f"  co[{idx:3d}] vgpr={vgpr:3d} sgpr={sgpr:2d} lds={lds:5d}B "
            f"scratch={scratch:3d}B wave={wsize} max_waves/simd={waves:2d} .text={tsz:6d}B"
        )

    w64_lds = [r for r in rows if r[4] == 64 and r[2] >= 16384]
    if w64_lds:
        print(f"\nWave64 pipelines with LDS >= 16 KB ({len(w64_lds)}):")
        for vgpr, scratch, lds, sgpr, wsize, waves, tsz, idx in w64_lds:
            print(
                f"  co[{idx:3d}] vgpr={vgpr:3d} sgpr={sgpr:2d} lds={lds:5d}B "
                f"wave={wsize} max_waves/simd={waves:2d} .text={tsz:6d}B"
            )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} FILE.rgp", file=sys.stderr)
        sys.exit(2)
    analyze(sys.argv[1])
