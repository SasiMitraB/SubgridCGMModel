#!/usr/bin/env python3
"""
System Resource & Task Monitor
- System overall: CPU, GPU Compute, RAM, and VRAM usage.
- Per-process tracking: Shows CPU, RAM, GPU Compute, and VRAM usage for each active
  Athena / AthenaK simulation or ML / Deep Learning training workload.
"""

import os
import re
import sys
import time
import argparse
import subprocess


def get_cpu_usage(interval=0.2):
    """Return (overall CPU %, [per-core CPU %]) sampled over `interval` seconds."""
    try:
        import psutil
        per_core = psutil.cpu_percent(interval=interval, percpu=True)
        total = sum(per_core) / len(per_core) if per_core else 0.0
        return total, per_core
    except ImportError:
        pass

    def read_cpu_times():
        """Map 'cpu' (aggregate) and 'cpuN' -> (idle, total) jiffies."""
        times = {}
        with open("/proc/stat", "r") as f:
            for line in f:
                if not line.startswith("cpu"):
                    break
                fields = line.split()
                parts = [float(x) for x in fields[1:8]]
                times[fields[0]] = (parts[3] + parts[4], sum(parts))
        return times

    def pct(t1, t2):
        idle_delta = t2[0] - t1[0]
        total_delta = t2[1] - t1[1]
        if total_delta <= 0:
            return 0.0
        return max(0.0, min(100.0, 100.0 * (1.0 - idle_delta / total_delta)))

    try:
        s1 = read_cpu_times()
        time.sleep(interval)
        s2 = read_cpu_times()
        cores = sorted((k for k in s2 if k != "cpu" and k in s1), key=lambda k: int(k[3:]))
        return pct(s1["cpu"], s2["cpu"]), [pct(s1[k], s2[k]) for k in cores]
    except Exception:
        return None, []


def parse_cpu_list(text):
    """Parse a kernel CPU list like '0-15,20,22-23' into a list of ints."""
    cpus = []
    for chunk in text.strip().split(","):
        if not chunk:
            continue
        if "-" in chunk:
            lo, hi = chunk.split("-")
            cpus.extend(range(int(lo), int(hi) + 1))
        else:
            cpus.append(int(chunk))
    return cpus


_CPU_INFO = None


def get_cpu_info():
    """Static CPU info (cached): model name and hybrid P/E-core classification.

    On Intel hybrid CPUs (Alder Lake and later) the kernel lists the logical CPUs of
    each core type in /sys/devices/cpu_core/cpus (P-cores) and
    /sys/devices/cpu_atom/cpus (E-cores). On non-hybrid CPUs these don't exist.
    """
    global _CPU_INFO
    if _CPU_INFO is not None:
        return _CPU_INFO

    model = None
    try:
        with open("/proc/cpuinfo", "r") as f:
            for line in f:
                if line.startswith("model name"):
                    model = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass

    def physical_cores(cpus):
        """Count distinct physical cores among logical CPUs (SMT siblings share one)."""
        cores = set()
        for c in cpus:
            try:
                with open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list") as f:
                    cores.add(f.read().strip())
            except Exception:
                cores.add(str(c))
        return len(cores)

    core_types = {}  # logical cpu index -> "P" / "E"
    groups = []      # (type letter, logical cpu list, physical core count)
    for letter, sysdir in (("P", "cpu_core"), ("E", "cpu_atom")):
        try:
            with open(f"/sys/devices/{sysdir}/cpus") as f:
                cpus = parse_cpu_list(f.read())
        except Exception:
            continue
        if cpus:
            groups.append((letter, cpus, physical_cores(cpus)))
            for c in cpus:
                core_types[c] = letter

    _CPU_INFO = {"model": model, "core_types": core_types, "groups": groups}
    return _CPU_INFO


def get_ram_usage():
    """Get overall RAM usage in GB and percentage."""
    try:
        import psutil
        mem = psutil.virtual_memory()
        return {
            "used_gb": mem.used / (1024 ** 3),
            "total_gb": mem.total / (1024 ** 3),
            "percent": mem.percent
        }
    except ImportError:
        pass

    try:
        meminfo = {}
        with open("/proc/meminfo", "r") as f:
            for line in f:
                parts = line.split(":")
                if len(parts) == 2:
                    key = parts[0].strip()
                    val = parts[1].strip().split()[0]
                    meminfo[key] = float(val)
        total_kb = meminfo.get("MemTotal", 0)
        avail_kb = meminfo.get("MemAvailable", 0)
        used_kb = total_kb - avail_kb
        percent = (used_kb / total_kb * 100) if total_kb > 0 else 0
        return {
            "used_gb": used_kb / (1024 ** 2),
            "total_gb": total_kb / (1024 ** 2),
            "percent": percent
        }
    except Exception:
        return None


def get_gpu_usage():
    """Query NVIDIA GPU usage and total VRAM."""
    try:
        cmd = [
            "nvidia-smi",
            "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits"
        ]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        gpus = []
        for line in result.stdout.strip().split("\n"):
            if not line.strip():
                continue
            idx, name, util, mem_used, mem_total = [x.strip() for x in line.split(",")]
            used_mb = float(mem_used)
            total_mb = float(mem_total)
            mem_pct = (used_mb / total_mb * 100) if total_mb > 0 else 0
            gpus.append({
                "index": idx,
                "name": name,
                "gpu_util_pct": float(util),
                "vram_used_gb": used_mb / 1024,
                "vram_total_gb": total_mb / 1024,
                "vram_pct": mem_pct
            })
        return gpus
    except Exception:
        return []


def get_active_tasks():
    """Detect active Athena simulations and ML training runs with per-process CPU, RAM, GPU, and VRAM."""
    my_pid = str(os.getpid())

    # 1. Per-process GPU SM compute utilization via nvidia-smi pmon
    gpu_sm = {}
    try:
        pmon = subprocess.run(["nvidia-smi", "pmon", "-c", "1"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for line in pmon.stdout.strip().split("\n"):
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            if len(parts) >= 5:
                p_id = parts[1]
                sm = parts[3]
                gpu_sm[p_id] = (sm + "%") if sm != "-" else "0%"
    except Exception:
        pass

    # 2. Per-process VRAM memory usage via nvidia-smi compute-apps
    gpu_vram = {}
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        for line in res.stdout.strip().split("\n"):
            if line.strip():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) >= 2:
                    mb = float(parts[1])
                    gpu_vram[parts[0]] = f"{mb/1024:.2f} GB" if mb >= 1024 else f"{int(mb)} MB"
    except Exception:
        pass

    # 3. System process list via ps
    try:
        res = subprocess.run(
            ["ps", "-eo", "pid,user,%cpu,%mem,rss,args"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True
        )
        lines = res.stdout.strip().split("\n")
    except Exception:
        return []

    detected = []
    ignored_patterns = [
        "codeium", "language_server", "extensionHost", "node", "gitstatusd", "btop", "grep"
    ]

    for line in lines[1:]:
        parts = line.strip().split(None, 5)
        if len(parts) < 6:
            continue
        pid, user, cpu, mem_pct, rss, cmd = parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]

        if pid == my_pid:
            continue
        if any(ign in cmd for ign in ignored_patterns):
            continue

        # Check Athena simulation
        is_athena = bool(
            re.search(r"(?:^|[\s/])(athena|athenak|athinput)\b", cmd, re.IGNORECASE) or
            ("prterun" in cmd and "athena" in cmd) or
            ("mpirun" in cmd and "athena" in cmd)
        )

        # Check ML Training
        is_ml = False
        if re.search(r"(?:python|torchrun|accelerate|deepspeed|train_)", cmd, re.IGNORECASE):
            if re.search(r"(train|fit|torch|tensorflow|jax|keras|lightning|wandb|model)", cmd, re.IGNORECASE):
                if "monitor_usage.py" not in cmd:
                    is_ml = True

        is_gpu = pid in gpu_vram or pid in gpu_sm

        if is_athena or is_ml or is_gpu:
            category_tags = []
            if is_athena:
                category_tags.append("Athena")
            if is_ml:
                category_tags.append("ML Training")
            if is_gpu and not category_tags:
                category_tags.append("GPU Compute")

            rss_mb = float(rss) / 1024
            ram_str = f"{rss_mb/1024:.2f} GB" if rss_mb >= 1024 else f"{rss_mb:.1f} MB"

            detected.append({
                "pid": pid,
                "user": user,
                "category": "/".join(category_tags),
                "cpu": f"{cpu}%",
                "ram": f"{ram_str} ({mem_pct}%)",
                "gpu": gpu_sm.get(pid, "0%"),
                "vram": gpu_vram.get(pid, "-"),
                "cmd": cmd
            })

    return detected


def format_bar(percent, length=20):
    """Generate a visual text progress bar."""
    filled = int(length * percent / 100)
    filled = max(0, min(length, filled))
    return f"[{'#' * filled}{'.' * (length - filled)}] {percent:5.1f}%"


def format_per_core(per_core, width, bar_len=6, core_types=None):
    """Lay out per-core mini bars in a grid that fits within `width` columns.

    Each cell is labelled with the core type ('P'/'E') on hybrid CPUs, else 'C'.
    """
    if not per_core:
        return []
    core_types = core_types or {}
    label_w = len(str(len(per_core) - 1))
    cell_w = 1 + label_w + 1 + (bar_len + 2) + 1 + 6  # "C" + idx + " " + [bar] + " " + "100.0%"
    gap = 3
    ncols = max(1, (width - 2 + gap) // (cell_w + gap))
    nrows = (len(per_core) + ncols - 1) // ncols
    out = []
    for r in range(nrows):
        cells = []
        for c in range(ncols):
            i = c * nrows + r  # column-major: cores run top-to-bottom
            if i < len(per_core):
                cells.append(f"{core_types.get(i, 'C')}{i:0{label_w}d} {format_bar(per_core[i], bar_len)}")
        out.append("  " + (" " * gap).join(cells))
    return out


def display_stats(cpu_interval=0.2, show_cores=True):
    cpu, per_core = get_cpu_usage(interval=cpu_interval)
    cpu_info = get_cpu_info()
    ram = get_ram_usage()
    gpus = get_gpu_usage()
    tasks = get_active_tasks()

    width = 95
    lines = []
    lines.append("=" * width)
    lines.append(f"  SYSTEM RESOURCE MONITOR - {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * width)

    # CPU model and core-type layout
    if cpu_info["model"]:
        lines.append(f"  CPU Model   : {cpu_info['model']}")
    if cpu_info["groups"]:
        desc = " + ".join(
            f"{n_phys} {letter}-cores ({len(cpus)} threads, CPU {cpus[0]}-{cpus[-1]})"
            for letter, cpus, n_phys in cpu_info["groups"]
        )
        lines.append(f"  Core Types  : {desc}")

    # Global CPU
    if cpu is not None:
        lines.append(f"  CPU Total   : {format_bar(cpu)} ({os.cpu_count()} vCPUs)")
    else:
        lines.append("  CPU Total   : N/A")

    # Average load per core type (hybrid CPUs only)
    if per_core and cpu_info["groups"]:
        for letter, cpus, _ in cpu_info["groups"]:
            vals = [per_core[c] for c in cpus if c < len(per_core)]
            if vals:
                lines.append(f"  {letter}-cores avg : {format_bar(sum(vals) / len(vals))}")

    # Per-core CPU
    if show_cores and per_core:
        hdr = "  Per-core    :"
        if cpu_info["groups"]:
            hdr += "  (P = performance core, E = efficiency core)"
        lines.append(hdr)
        lines.extend(format_per_core(per_core, width, core_types=cpu_info["core_types"]))

    # Global RAM
    if ram is not None:
        ram_bar = format_bar(ram["percent"])
        lines.append(f"  RAM Total   : {ram_bar} ({ram['used_gb']:.2f} / {ram['total_gb']:.2f} GB)")
    else:
        lines.append("  RAM Total   : N/A")

    # Global GPU / VRAM
    if gpus:
        lines.append("-" * width)
        for gpu in gpus:
            lines.append(f"  GPU {gpu['index']} [{gpu['name']}]:")
            lines.append(f"    GPU Compute : {format_bar(gpu['gpu_util_pct'])}")
            vram_bar = format_bar(gpu['vram_pct'])
            lines.append(f"    VRAM Usage  : {vram_bar} ({gpu['vram_used_gb']:.2f} / {gpu['vram_total_gb']:.2f} GB)")
    else:
        lines.append("-" * width)
        lines.append("  GPU / VRAM  : No NVIDIA GPU detected or nvidia-smi unavailable")

    # Athena & ML Tasks Section
    lines.append("-" * width)
    lines.append("  ACTIVE PROCESS USAGE (Athena / ML Training / GPU Workloads):")
    if tasks:
        lines.append(f"  {'USER':<9} {'TYPE':<12} {'PID':<8} {'CPU%':<8} {'RAM (RSS)':<16} {'GPU%':<8} {'VRAM':<10} COMMAND")
        lines.append(f"  {'-'*7}   {'-'*10}   {'-'*6}   {'-'*6}   {'-'*14}   {'-'*6}   {'-'*8}   {'-'*20}")
        for t in tasks:
            cmd_preview = t['cmd']
            if len(cmd_preview) > 55:
                cmd_preview = cmd_preview[:52] + "..."
            lines.append(f"  {t['user']:<9} {t['category']:<12} {t['pid']:<8} {t['cpu']:<8} {t['ram']:<16} {t['gpu']:<8} {t['vram']:<10} {cmd_preview}")
    else:
        lines.append("  No active Athena simulations or ML training processes detected.")

    lines.append("=" * width)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Monitor CPU, GPU, RAM, VRAM, and Athena/ML workloads.")
    parser.add_argument("-w", "--watch", action="store_true", help="Live monitor continuously")
    parser.add_argument("-i", "--interval", type=float, default=1.0, help="Refresh interval in seconds (default: 1.0)")
    parser.add_argument("--no-cores", action="store_true", help="Hide the per-core CPU utilization grid")
    args = parser.parse_args()
    show_cores = not args.no_cores

    if args.watch:
        try:
            while True:
                sys.stdout.write("\033[H\033[J")
                print(display_stats(cpu_interval=min(0.2, args.interval), show_cores=show_cores))
                time.sleep(max(0.0, args.interval - 0.2))
        except KeyboardInterrupt:
            print("\nStopped.")
    else:
        print(display_stats(cpu_interval=0.2, show_cores=show_cores))


if __name__ == "__main__":
    main()
