"""Per-dispatch GPU time from the SQTT streams of an .rgp capture (RDNA1/2,
gfx10; RESEARCH 23.1). Builds on rgp_sqtt.py (token decoder).

How a dispatch is found and timed:
- The driver writes RGP markers as a dword stream into SQ_THREAD_TRACE_
  USERDATA_2/3 (REG tokens at 0xc342/0xc343). Each marker starts with a dword
  whose low 4 bits name it; an EVENT marker (identifier 0) with api_type 6 is
  a vkCmdDispatch and carries cb_id and cmd_id (its index in the command
  buffer); BIND_PIPELINE (identifier 12) carries the 64-bit api PSO hash.
- Every wave start/end is a token with a time stamp in shader clocks. A wave
  belongs to the last dispatch marker before its start (the command
  processor launches dispatches in order).
- Per dispatch and shader engine: busy = first wave start .. last wave end;
  the two SE streams share a time base (checked: same marker, same time),
  so a dispatch's span is the min start .. max end over both SEs.
- Kernel names: PsoCorrelation maps the api PSO hash to the internal hash,
  COLoadEvent lists internal hashes in load order, and odana creates its
  pipelines in a fixed order. Pass the "[pipeline NAME]" lines that
  ODANA_VK_PIPELINE_STATS=1 prints (same exe) as NAMES to label them;
  without it the hash is shown.

Inputs: an .rgp file, optional NAMES file, optional --ghz (shader clock;
default from the realtime TIMESTAMP tokens at kRealtimeHz).
Output: per-pipeline totals (count, busy us, mean, share), the idle time
between dispatches, and the wall span.
Usage: .venv/bin/python -I scratch/rgp_dispatch.py FILE.rgp [NAMES] [--ghz G]

Extending: per-instruction timing would need INST tokens (only present when
the capture enables instruction tracing for a target SE).
"""

import re
import struct
import sys
from collections import defaultdict

sys.path.insert(0, "scratch")
from rgp_chunks import chunks  # noqa: E402
from rgp_sqtt import decode, field  # noqa: E402

USERDATA_2, USERDATA_3 = 0xC342, 0xC343
MARKER_EVENT, MARKER_CB_START, MARKER_CB_END = 0, 1, 2
MARKER_BARRIER_START, MARKER_BARRIER_END = 3, 4
MARKER_USER_EVENT, MARKER_GENERAL_API, MARKER_SYNC = 5, 6, 7
MARKER_LAYOUT, MARKER_BIND_PIPELINE = 8, 12
API_DISPATCH = 6
# Fixed marker lengths in dwords (Mesa ac_sqtt markers).
MARKER_DWORDS = {
    MARKER_CB_START: 4,
    MARKER_CB_END: 3,
    MARKER_BARRIER_START: 2,
    MARKER_BARRIER_END: 2,
    MARKER_GENERAL_API: 1,
    MARKER_SYNC: 1,
    MARKER_LAYOUT: 2,
    MARKER_BIND_PIPELINE: 3,
}
EVENT_DWORDS, EVENT_DIMS_DWORDS = 3, 3
TIMESTAMP_REALTIME = 2
kRealtimeHz = 100e6  # RDNA realtime counter (GPU_TIMESTAMP), 100 MHz
PSO_ENTRY, CO_LOAD_ENTRY = 96, 40


def se_events(data):
    """One SE stream -> (markers, waves, realtime pairs).

    markers: list of (time, kind, payload dict); waves: list of (start, end);
    realtime: list of (shader time, realtime ticks)."""
    pending = []  # (time, dword) of the marker being assembled
    markers = []
    open_waves = {}
    waves = []
    realtime = []
    for tok, now, bits in decode(data):
        if tok == "WAVE_START":
            key = (field(bits, 7, 1), field(bits, 10, 3), field(bits, 8, 2), field(bits, 13, 5))
            open_waves[key] = now
        elif tok == "WAVE_END":
            key = (field(bits, 8, 1), field(bits, 11, 3), field(bits, 9, 2), field(bits, 15, 5))
            start = open_waves.pop(key, None)
            if start is not None:
                waves.append((start, now))
        elif tok == "REG" and field(bits, 16, 16) in (USERDATA_2, USERDATA_3):
            pending.append((now, field(bits, 32, 32)))
            parse_markers(pending, markers)
        elif tok == "TIMESTAMP" and (bits >> 14) & 3 == TIMESTAMP_REALTIME:
            realtime.append((now, bits >> 16))
    return markers, waves, realtime


def parse_markers(pending, markers):
    """Consumes complete markers from the front of `pending` into `markers`."""
    while pending:
        t, d0 = pending[0]
        kind = d0 & 0xF
        if kind == MARKER_EVENT:
            need = EVENT_DWORDS + (EVENT_DIMS_DWORDS if d0 >> 31 else 0)
        elif kind == MARKER_USER_EVENT:
            need = 1 if (d0 >> 12) & 0xFF != 0 else 2  # pop has no string
            if len(pending) >= 2 and need == 2:
                need = 2 + (pending[1][1] + 3) // 4
        else:
            need = MARKER_DWORDS.get(kind, 1)
        if len(pending) < need:
            return
        dw = [d for _, d in pending[:need]]
        del pending[:need]
        if kind == MARKER_EVENT and (dw[0] >> 7) & 0xFFFFFF == API_DISPATCH:
            markers.append((t, "dispatch", {"cb": dw[1] & 0xFFFFF, "cmd": dw[2]}))
        elif kind == MARKER_BIND_PIPELINE:
            markers.append((t, "bind", {"hash": dw[1] | dw[2] << 32}))
        elif kind == MARKER_CB_START:
            markers.append((t, "cb_start", {}))


def dispatch_spans(markers, waves):
    """[(launch time, pso hash, first start, last end, waves)] in order."""
    out = []
    pso = 0
    for t, kind, p in markers:
        if kind == "bind":
            pso = p["hash"]
        elif kind == "dispatch":
            out.append([t, pso, None, None, 0])
    launches = [d[0] for d in out]
    import bisect

    for start, end in waves:
        i = bisect.bisect_right(launches, start) - 1
        if i < 0:
            continue
        d = out[i]
        d[2] = start if d[2] is None else min(d[2], start)
        d[3] = end if d[3] is None else max(d[3], end)
        d[4] += 1
    return out


def pso_names(path, names_file):
    """api PSO hash -> kernel name via PsoCorrelation, COLoadEvent order and
    the pipeline creation order printed by ODANA_VK_PIPELINE_STATS=1."""
    if names_file is None:
        return {}
    # Not anchored: PowerShell may prefix a stderr line with "exe : ".
    names = re.findall(r"\[pipeline (\S+)\]", open(names_file, encoding="utf-8-sig", errors="replace").read())
    pso = co = None
    for name, _c, _v, _h, data in chunks(path):
        if name == "PsoCorrelation":
            pso = data
        elif name == "COLoadEvent":
            co = data
    internal_to_api = {}
    for off in range(0, len(pso), PSO_ENTRY):
        api = struct.unpack_from("<Q", pso, off + 8)[0]
        internal_to_api[pso[off + 16 : off + 32]] = api
    loads = [co[off + 16 : off + 32] for off in range(0, len(co), CO_LOAD_ENTRY)]
    if len(loads) != len(names):
        print(f"warning: {len(loads)} code objects but {len(names)} names; labels may be off")
    # Specialized variants share a name: number them in creation order.
    seen = defaultdict(int)
    labels = {}
    for h, n in zip(loads, names):
        seen[n] += 1
        labels[internal_to_api.get(h)] = n if seen[n] == 1 else f"{n}#{seen[n]}"
    return labels


def shader_hz(realtime):
    """Shader clock from (shader time, realtime) pairs over the capture."""
    (s0, r0), (s1, r1) = realtime[0], realtime[-1]
    return (s1 - s0) / (r1 - r0) * kRealtimeHz


def main(argv):
    path = argv[1]
    names_file = next((a for a in argv[2:] if not a.startswith("--") and not re.match(r"^[\d.]+$", a)), None)
    ghz = float(argv[argv.index("--ghz") + 1]) if "--ghz" in argv else None
    per_se = []
    for name, _c, _v, header, data in chunks(path):
        if name == "SqttData":
            se = struct.unpack_from("<I", header, 4)[0]
            per_se.append((se, *se_events(data)))
    hz = ghz * 1e9 if ghz else shader_hz(per_se[0][3])
    us = 1e6 / hz
    spans = [dispatch_spans(m, w) for _se, m, w, _r in per_se]
    n = min(len(s) for s in spans)
    skew = max(abs(s[i][0] - spans[0][i][0]) for s in spans for i in range(0, n, max(1, n // 50)))
    merged = []
    for i in range(n):
        parts = [s[i] for s in spans if s[i][2] is not None]
        if not parts:
            continue
        merged.append(
            (spans[0][i][0], spans[0][i][1], min(p[2] for p in parts), max(p[3] for p in parts), sum(p[4] for p in parts))
        )
    labels = pso_names(path, names_file)
    by_pso = defaultdict(lambda: [0, 0, 0])
    idle = 0
    for j, (_t, pso, s, e, w) in enumerate(merged):
        agg = by_pso[pso]
        agg[0] += 1
        agg[1] += e - s
        agg[2] += w
        if j:
            idle += max(0, s - merged[j - 1][3])
    busy = sum(a[1] for a in by_pso.values())
    wall = merged[-1][3] - merged[0][2]
    print(f"shader clock {hz / 1e9:.3f} GHz, SE marker skew {skew} clk, dispatches {len(merged)} (SE counts {[len(s) for s in spans]})")
    print(f"wall {wall * us / 1e3:.2f} ms  busy(sum of spans) {busy * us / 1e3:.2f} ms  idle between {idle * us / 1e3:.2f} ms")
    print(f"{'kernel':<34}{'count':>7}{'total ms':>10}{'mean us':>9}{'share':>7}{'waves/d':>9}")
    for pso, (cnt, tot, w) in sorted(by_pso.items(), key=lambda kv: -kv[1][1]):
        label = labels.get(pso, f"pso {pso:016x}")
        print(f"{label:<34}{cnt:>7}{tot * us / 1e3:>10.3f}{tot * us / cnt:>9.2f}{100 * tot / busy:>6.1f}%{w / cnt:>9.0f}")


if __name__ == "__main__":
    main(sys.argv)
