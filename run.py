#!/usr/bin/env python3
"""nki.execute recompiles the kernel on every call, even with identical shapes, so each call
costs about a second. Loading the NEFF once and executing it directly costs tens of microseconds.

    python run.py            # needs a trn2 instance (one NeuronCore)
"""
import os
import sys
import time
import numpy as np
import trn
import nki
import nki.isa as nisa
import nki.language as nl

P, F = 128, 16


@nki.jit
def add_one(x):
    out = nl.ndarray(x.shape, nl.float32, buffer=nl.shared_hbm)
    t = nl.ndarray(x.shape, nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=x)
    nisa.tensor_scalar(dst=t, data=t, op0=nl.add, operand0=1.0)
    nisa.dma_copy(dst=out, src=t)
    return out


def main():
    trn.header("nki.execute: time per call with identical inputs")
    x = np.zeros((P, F), np.float32)
    bindir = os.path.dirname(os.path.abspath(sys.executable))
    os.environ["PATH"] = bindir + os.pathsep + os.environ.get("PATH", "")
    times = []
    for i in range(6):
        t0 = time.perf_counter()
        y = nki.execute(add_one, x)
        times.append(time.perf_counter() - t0)
        print(f"nki.execute call {i + 1}: {times[-1] * 1e3:8.1f} ms   output[0,0] = {np.asarray(y)[0, 0]}")

    neff, _ = trn.compile_trn2(add_one, x)
    dev = trn.Device(0)
    model = dev.load(neff)
    dev.run(neff, {"x": x}, model=model)
    t0 = time.perf_counter()
    for _ in range(100):
        dev.run(neff, {"x": x}, model=model)
    per = (time.perf_counter() - t0) / 100
    print(f"\nsame kernel, NEFF loaded once, nrtpy execute (incl. allocating and reading small tensors): {per * 1e3:.3f} ms per call")
    steady = float(np.median(times[1:]))
    print(f"nki.execute after the first call: median {steady * 1e3:.0f} ms per call = {steady / per:.0f}x the direct path")
    return trn.verdict(steady > 0.3, "nki.execute recompiles on every call")


if __name__ == "__main__":
    sys.exit(main())
