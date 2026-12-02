"""In-process VRAM gate: Python-side replacement for the PowerShell Wait-Vram.

Long GPU jobs on this shared machine repeatedly crashed with CUDA
"unknown error" when launched while another project held the card.  The
queue scripts guard against this with a PowerShell Wait-Vram loop; this
module provides the same protection inside Python, so notebook cells and
directly-launched scripts get it too.

    from snf_xy.vram_gate import wait_for_vram
    wait_for_vram(min_free_mib=4000)      # blocks until enough VRAM is free
    ... torch/CUDA work ...

Only waits and reports; it never touches other processes.
"""
import subprocess
import time


def query_free_vram_mib(index=0):
    """Free VRAM in MiB via nvidia-smi (works before torch initialises CUDA).
    Returns None if the query fails (no GPU / driver issue)."""
    try:
        out = subprocess.run(
            ['nvidia-smi', f'--id={index}',
             '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=15)
        return int(out.stdout.strip().splitlines()[0])
    except Exception:
        return None


def wait_for_vram(min_free_mib=4000, poll_s=30, timeout_s=None, index=0,
                  verbose=True):
    """Block until at least min_free_mib of VRAM is free.

    Returns True when the gate opens; False on timeout or if nvidia-smi is
    unavailable (caller may proceed on CPU in that case).
    """
    t0 = time.time()
    while True:
        free = query_free_vram_mib(index)
        if free is None:
            if verbose:
                print('[vram_gate] nvidia-smi unavailable; not gating')
            return False
        if free >= min_free_mib:
            if verbose:
                print(f'[vram_gate] {free} MiB free >= {min_free_mib} MiB, go')
            return True
        if timeout_s is not None and time.time() - t0 > timeout_s:
            if verbose:
                print(f'[vram_gate] timeout after {timeout_s}s '
                      f'({free} MiB free < {min_free_mib} MiB)')
            return False
        if verbose:
            print(f'[vram_gate] {free} MiB free < {min_free_mib} MiB, '
                  f'sleeping {poll_s}s', flush=True)
        time.sleep(poll_s)
