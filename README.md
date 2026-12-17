# nki.execute recompiles the kernel on every call (~1.5 s per call)

**Area:** tooling / performance · **Status:** reproduces on the latest Neuron releases (2026-12-17) · **Run time:** under a minute

Calling `nki.execute(kernel, x)` six times with identical inputs: the first call takes ~9 s, every later call ~1.5 s, because the kernel is recompiled each time. Loading the NEFF once and executing it through `nrtpy` takes about 1 ms per call including small tensor allocation (tens of microseconds for the launch alone).

## Expected

A compile cache keyed on the kernel and the input shapes and dtypes, or a documented compile-once / run-many API.

## Why it matters

`nki.execute` cannot be used in any loop; every user has to write a NEFF loader with private APIs (as `trn.py` here does).

## Run

Needs a trn2 instance; uses one NeuronCore.

```bash
pip install --extra-index-url https://pip.repos.neuron.amazonaws.com \
    nki==0.8.0 neuronx-cc==2.29.16866.0 nrtpy==2.36.8 numpy
python run.py
```

The last line is `VERDICT: REPRODUCED` or `VERDICT: NOT REPRODUCED`. To pick a core: `NEURON_RT_VISIBLE_CORES=3 python run.py`.

Files: `run.py` (the kernel and the check), `trn.py` (small helpers: compile once, run in `nki.simulate`, in the compiled-program simulation and on the device). `trn.py` uses private names of nki 0.8.0 to compile without executing; it is the only file to adapt on another release.

## Output on trn2

```text
nki.execute: time per call with identical inputs
nki.execute call 1:   9036.7 ms   output[0,0] = 1.0
nki.execute call 2:   1765.5 ms   output[0,0] = 1.0
nki.execute call 3:   1829.0 ms   output[0,0] = 1.0
nki.execute call 4:   1706.1 ms   output[0,0] = 1.0
nki.execute call 5:   1735.8 ms   output[0,0] = 1.0
nki.execute call 6:   1651.3 ms   output[0,0] = 1.0

same kernel, NEFF loaded once, nrtpy execute (incl. allocating and reading small tensors): 1.161 ms per call
nki.execute after the first call: median 1736 ms per call = 1495x the direct path

VERDICT: REPRODUCED -- nki.execute recompiles on every call
```

Full log: [`results/2026-12-17_trn2.log`](results/2026-12-17_trn2.log).

## Environment

| | |
|---|---|
| Instance | trn2.48xlarge, one NeuronCore, `NEURON_LOGICAL_NC_CONFIG=1` (also seen on trn2.3xlarge, 2026-12-10) |
| OS / driver | Ubuntu 24.04.5, aws-neuronx-dkms 2.32.6.0 |
| Packages | nki 0.8.0, neuronx-cc 2.29.16866.0, nrtpy 2.36.8, libnrt 2.36.8, numpy 2.5.5, Python 3.12.3 |

These are the newest releases on pip.repos.neuron.amazonaws.com as of 2026-12-17.

## Context

Found while writing numerical NKI kernels for Trainium2. Reported to the AWS Neuron team.

Author: Hokin Deng <hokinxqdeng@gmail.com> · License: Apache-2.0
