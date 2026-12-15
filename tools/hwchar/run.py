import json, os, platform, subprocess, statistics, sys
from pathlib import Path


def read(path):
    p = Path(path)
    return p.read_text().strip() if p.exists() else "unavailable"


cpu = "/sys/devices/system/cpu/"
info = dict(
    line.split(":", 1)
    for line in read("/proc/cpuinfo").split("\n\n")[0].replace("\t", "").splitlines()
    if ":" in line
)
flags = info["flags"].split()
hw = dict(
    model=info["model name"].strip(),
    cores=len(
        set(
            subprocess.check_output(
                ["lscpu", "-p=SOCKET,CORE"], text=True
            ).splitlines()[4:]
        )
    ),
    threads=len(os.sched_getaffinity(0)),
    quota=read("/sys/fs/cgroup/cpu.max"),
    os=platform.platform(),
    compiler=subprocess.getoutput("c++ --version").splitlines()[0],
    governor=read(cpu + "cpu0/cpufreq/scaling_governor"),
    turbo_disabled=read(cpu + "intel_pstate/no_turbo"),
    isa={
        x: x in flags for x in ["avx2", "avx512f", "fma", "avx512_vnni", "avx512_bf16"]
    },
)
for p in Path(cpu + "cpu0/cache").glob("index*"):
    if read(p / "type") != "Instruction":
        hw["L" + read(p / "level")] = int(read(p / "size").rstrip("K")) * 1024
        hw["line"] = int(read(p / "coherency_line_size"))
samples = {}
for i in range(4):
    for line in subprocess.check_output([sys.argv[1]], text=True).splitlines():
        k, v = line.split()
        if i:
            samples.setdefault(k, []).append(float(v))
hw["median"] = {k: statistics.median(v) for k, v in samples.items()}
hw["samples"] = samples
print(json.dumps(hw, indent=2))
