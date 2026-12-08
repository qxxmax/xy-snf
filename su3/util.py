"""Shared plumbing for the su3 package: repo path bootstrap, VRAM/RAM audit.

Action normalization used throughout this package (restated per instructions):
    S = -(beta/3) sum_{x,mu} Re Tr(U_x^dagger U_{x+mu}),  U_x in SU(3).
"""
import ctypes
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUT_DIR = os.path.join(HERE, "out")


def bootstrap():
    """Make repo-root imports (ref_chain_aware, snf_xy) work from anywhere."""
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    os.makedirs(OUT_DIR, exist_ok=True)


def peak_host_ram_mib():
    """Peak working set of this process in MiB (Windows, via psapi)."""
    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_uint32),
                    ("PageFaultCount", ctypes.c_uint32),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t)]
    pmc = PMC()
    pmc.cb = ctypes.sizeof(PMC)
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        fn = k32.K32GetProcessMemoryInfo
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_uint32]
        ok = fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    except (AttributeError, OSError):
        ok = 0
    return pmc.PeakWorkingSetSize / 2**20 if ok else float("nan")


def own_vram_mib_nvidia_smi():
    """This process's total VRAM per nvidia-smi (incl. CUDA context), or None."""
    import subprocess
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15)
        me = os.getpid()
        for line in out.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) == me:
                return float(parts[1])
    except Exception:
        pass
    return None


def mem_report(tag=""):
    """Measured (not estimated) peak memory; prints and returns a dict."""
    rep = {"peak_host_ram_mib": round(peak_host_ram_mib(), 1)}
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            rep["peak_vram_alloc_mib"] = round(
                torch.cuda.max_memory_allocated() / 2**20, 1)
            rep["peak_vram_reserved_mib"] = round(
                torch.cuda.max_memory_reserved() / 2**20, 1)
            rep["nvidia_smi_process_mib"] = own_vram_mib_nvidia_smi()
    except Exception:
        pass
    print(f"[mem{(' ' + tag) if tag else ''}] " +
          " ".join(f"{k}={v}" for k, v in rep.items()), flush=True)
    return rep


def save_json(name, payload):
    bootstrap()
    path = os.path.join(OUT_DIR, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    print(f"[saved] {path}", flush=True)
    return path
