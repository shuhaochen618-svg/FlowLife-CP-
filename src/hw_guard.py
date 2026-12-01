"""Hardware Watchdog & Resource Limiter for idea007 (CF-TimeXer) on RTX 4070 Laptop GPU."""

from __future__ import annotations

import gc
import os

# Must be set before numpy / torch / lightgbm initialize thread pools
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
os.environ.setdefault("NUMEXPR_MAX_THREADS", "6")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "6")

from dataclasses import dataclass, field
from typing import Dict

import psutil
import torch

torch.set_num_threads(6)
try:
    torch.set_num_interop_threads(2)
except RuntimeError:
    pass

if torch.cuda.is_available():
    try:
        # Cap PyTorch CUDA allocator at 72% of RTX 4070 8.59 GB VRAM (~6.1 GB)
        torch.cuda.set_per_process_memory_fraction(0.72, 0)
    except RuntimeError:
        pass


@dataclass
class HardwareTelemetryTracker:
    soft_flush_pct: float = 82.0
    hard_abort_pct: float = 88.0
    peak_sys_ram_pct: float = 0.0
    peak_proc_rss_mb: float = 0.0
    peak_gpu_vram_pct: float = 0.0
    peak_gpu_used_mb: float = 0.0
    flush_events: int = 0
    _proc: psutil.Process = field(default_factory=lambda: psutil.Process(os.getpid()), repr=False)

    def check(self, tag: str = "") -> Dict[str, float]:
        vm = psutil.virtual_memory()
        ram_pct = float(vm.percent)
        rss_mb = float(self._proc.memory_info().rss) / (1024.0 * 1024.0)

        vram_pct = 0.0
        vram_used_mb = 0.0
        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info(0)
            used_b = total_b - free_b
            vram_pct = float(used_b) / max(float(total_b), 1.0) * 100.0
            vram_used_mb = float(used_b) / (1024.0 * 1024.0)

        if ram_pct >= self.soft_flush_pct or vram_pct >= self.soft_flush_pct:
            self.flush_events += 1
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            vm = psutil.virtual_memory()
            ram_pct = float(vm.percent)
            rss_mb = float(self._proc.memory_info().rss) / (1024.0 * 1024.0)
            if torch.cuda.is_available():
                free_b, total_b = torch.cuda.mem_get_info(0)
                used_b = total_b - free_b
                vram_pct = float(used_b) / max(float(total_b), 1.0) * 100.0
                vram_used_mb = float(used_b) / (1024.0 * 1024.0)

        self.peak_sys_ram_pct = max(self.peak_sys_ram_pct, ram_pct)
        self.peak_proc_rss_mb = max(self.peak_proc_rss_mb, rss_mb)
        self.peak_gpu_vram_pct = max(self.peak_gpu_vram_pct, vram_pct)
        self.peak_gpu_used_mb = max(self.peak_gpu_used_mb, vram_used_mb)

        if ram_pct >= self.hard_abort_pct or vram_pct >= self.hard_abort_pct:
            raise MemoryError(
                f"[HW_GUARD ABORT @ {tag}] Safety ceiling (<{self.hard_abort_pct:.1f}%) breached! "
                f"SysRAM={ram_pct:.1f}% (ProcRSS={rss_mb:.1f}MB), GPU_VRAM={vram_pct:.1f}% ({vram_used_mb:.1f}MB)."
            )

        return {
            "sys_ram_pct": round(ram_pct, 2),
            "proc_rss_mb": round(rss_mb, 2),
            "gpu_vram_pct": round(vram_pct, 2),
            "gpu_used_mb": round(vram_used_mb, 2),
        }

    def summary_dict(self) -> Dict[str, float]:
        self.check("final_summary")
        return {
            "hard_ceiling_pct": self.hard_abort_pct,
            "peak_sys_ram_pct": round(self.peak_sys_ram_pct, 2),
            "peak_proc_rss_mb": round(self.peak_proc_rss_mb, 2),
            "peak_gpu_vram_pct": round(self.peak_gpu_vram_pct, 2),
            "peak_gpu_used_mb": round(self.peak_gpu_used_mb, 2),
            "flush_events": int(self.flush_events),
        }


GLOBAL_HW_GUARD = HardwareTelemetryTracker()
