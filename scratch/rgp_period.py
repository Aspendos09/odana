"""Finds which bench phase an RGP capture holds from its SPM time series
(RESEARCH 19): decode repeats once per token (~20-30 ms), a prompt chunk of
512 tokens takes far longer than the 375 ms SPM window.

Inputs: one or more .rgp files. Prints, per file, the strongest
autocorrelation period of L2-miss traffic between 2 and 150 ms and the GPU
timestamp of the first SPM sample (to order captures of one process).
With two files it also prints the correlation of their L2-miss series
(1.0 means the same workload at the same offset).
Usage: .venv/bin/python -I scratch/rgp_period.py A.rgp [B.rgp]

Extending: per-pipeline timing needs SQTT decoding, which this does not do.
"""

import struct
import sys

import numpy as np

sys.path.insert(0, "scratch")
from rgp_chunks import chunks  # noqa: E402

BIN_MS = 0.1  # resample width; well below any kernel train we look for
MIN_PERIOD_MS, MAX_PERIOD_MS = 2.0, 150.0
GPU_HZ = 100e6  # RDNA2 GPU timestamp counter (SystemInfo gpuCounterFreq)
L0_REQ_COUNTER, L2_MISS_COUNTER = 9, 20  # DerivedSpmCtr indices (rgp_analyze.py)
MIN_GAP_MS = 0.05  # shorter idle runs are dispatch boundaries, not host waits


def series(path):
    """(first GPU timestamp, L2 miss per BIN_MS bin, (CPU, GPU) calibration,
    idle gap lengths in ms)."""
    session, counter, l0, calib = None, None, None, None
    for name, _c, _v, hdr, body in chunks(path):
        if name == "ClockCalibration":
            calib = struct.unpack_from("<QQ", body, 8)  # (CPU QPC, GPU 100 MHz)
        elif name == "SpmSession":
            session = np.frombuffer(body, dtype="<u8")
        elif name == "DerivedSpmCtr":
            idx = struct.unpack("<6I", hdr)[1]
            if idx == L2_MISS_COUNTER:
                counter = body
            elif idx == L0_REQ_COUNTER:
                l0 = body
    n = len(session)
    vals = np.frombuffer(counter, dtype="<f8", count=n)
    t_ms = (session - session[0]) / GPU_HZ * 1e3
    bins = (t_ms / BIN_MS).astype(int)
    out = np.bincount(bins, weights=vals)
    idle = np.frombuffer(l0, dtype="<f8", count=n) == 0
    return int(session[0]), out, calib, idle_gaps(idle, t_ms)


def idle_gaps(idle, t_ms):
    """Lengths (ms) of runs of SPM samples with no L0 request (GPU idle),
    keeping runs of at least MIN_GAP_MS."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], idle.astype(int), [0]])))
    starts, ends = edges[::2], edges[1::2]
    lengths = t_ms[np.minimum(ends, len(t_ms) - 1)] - t_ms[starts]
    return lengths[lengths >= MIN_GAP_MS]


def period_ms(x):
    """Lag (ms) with the highest normalized autocorrelation in range, and it."""
    x = x - x.mean()
    f = np.fft.rfft(x, 2 * len(x))
    ac = np.fft.irfft(f * np.conj(f))[: len(x)]
    ac /= ac[0]
    lo, hi = int(MIN_PERIOD_MS / BIN_MS), int(MAX_PERIOD_MS / BIN_MS)
    lag = lo + int(np.argmax(ac[lo:hi]))
    return lag * BIN_MS, ac[lag]


def place(path, spm_t0, calib):
    """Prints where the SPM window starts relative to the run, from the QPC
    file rgp_capture.ps1 writes next to the capture (X.rgp.qpc.txt)."""
    try:
        words = open(path + ".qpc.txt", encoding="utf-8-sig").read().split()
    except OSError:
        return
    start, end, freq = int(words[2]), int(words[4]), int(words[6])
    cpu = calib[0] + (spm_t0 - calib[1]) / GPU_HZ * freq
    print(f"  SPM window starts {(cpu - start) / freq:.2f} s after exe start, "
          f"{(end - cpu) / freq:.2f} s before exit (run {(end - start) / freq:.2f} s)")


def main(paths):
    loaded = [series(p) for p in paths]
    for p, (t0, x, calib, gaps) in zip(paths, loaded):
        per, strength = period_ms(x)
        span = len(x) * BIN_MS
        print(f"{p}: t0={t0}  period {per:.1f} ms (autocorr {strength:.2f})  bins {len(x)}")
        print(f"  idle gaps >= {MIN_GAP_MS} ms: {len(gaps)}, total {gaps.sum():.2f} ms "
              f"({100 * gaps.sum() / span:.1f}% of {span:.0f} ms), longest "
              f"{gaps.max() if len(gaps) else 0:.2f} ms")
        place(p, t0, calib)
    if len(loaded) == 2:
        a, b = loaded[0][1], loaded[1][1]
        n = min(len(a), len(b))
        print(f"corr(L2 miss A, B) = {np.corrcoef(a[:n], b[:n])[0, 1]:.3f}")


if __name__ == "__main__":
    main(sys.argv[1:])
