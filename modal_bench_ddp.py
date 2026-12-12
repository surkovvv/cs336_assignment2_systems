"""Run the two-rank XL DDP benchmark or collect Nsight Systems traces.

From assignment2-systems:
    uvx modal run modal_bench_ddp.py --gpu H200 --nsight

Use --implementation baseline or --implementation overlap to select one mode.
Use --use-optimizer-sharding to shard the optimizer state.
"""

import shutil
import sqlite3
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import modal

from modal_common import PROJECT, REMOTE_PROJECT, image, with_nsys

app = modal.App("cs336-bench-ddp")
DEFAULT_GPU = "A100-80GB"
WORLD_SIZE = 2
IMPLEMENTATIONS = ("baseline", "overlap")
VOLUME_NAME = "cs336-profile-results"
results_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def print_gpu_info():
    subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,driver_version",
            "--format=csv",
        ],
        check=True,
    )
    subprocess.run(["nvidia-smi", "topo", "-m"], check=False)


def benchmark_command(implementation: str, use_optimizer_sharding: bool = False) -> list[str]:
    command = [
        str(REMOTE_PROJECT / ".venv/bin/python"), "-u", "-m", "cs336_systems.bench_ddp",
        "--implementation", implementation,
    ]
    if use_optimizer_sharding:
        command.append("--use_optimizer_sharding")
    return command


@app.function(image=image, gpu=f"{DEFAULT_GPU}:{WORLD_SIZE}", cpu=4, memory=32768,
              timeout=1800, scaledown_window=2, max_containers=1)
def run(implementation: str = "overlap", use_optimizer_sharding: bool = False):
    print_gpu_info()
    subprocess.run(benchmark_command(implementation, use_optimizer_sharding), cwd=REMOTE_PROJECT, check=True)


@app.function(image=with_nsys(image), gpu=f"{DEFAULT_GPU}:{WORLD_SIZE}", cpu=4, memory=32768,
              timeout=1800, scaledown_window=2, max_containers=1, volumes={"/results": results_volume})
def profile(implementations: tuple[str, ...], run_id: str, use_optimizer_sharding: bool = False):
    print_gpu_info()
    destination = Path("/results") / run_id
    destination.mkdir(exist_ok=False)
    with TemporaryDirectory() as workdir:
        for implementation in implementations:
            prefix = Path(workdir) / implementation
            print(f"Profiling {implementation} DDP", flush=True)
            subprocess.run([
                "nsys", "profile", "--trace=cuda-sw,nvtx", "--cuda-trace-scope=process-tree",
                "--sample=none", "--cpuctxsw=none", "--export=sqlite", "--output", str(prefix),
                "--", *benchmark_command(implementation, use_optimizer_sharding), "--steps", "1",
            ], cwd=REMOTE_PROJECT, check=True)

            report = prefix.with_suffix(".nsys-rep")
            database = prefix.with_suffix(".sqlite")
            with sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True) as db:
                gpu_count, = db.execute("SELECT COUNT(DISTINCT deviceId) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
                markers = {row[0] for row in db.execute("SELECT DISTINCT text FROM NVTX_EVENTS WHERE end IS NOT NULL")}
            expected_markers = {f"rank {rank} / backward" for rank in range(WORLD_SIZE)}
            if gpu_count != WORLD_SIZE or not expected_markers.issubset(markers):
                raise RuntimeError(f"{implementation}: expected CUDA kernels and backward markers from both ranks")

            shutil.copyfile(report, destination / report.name)
            results_volume.commit()


@app.local_entrypoint()
def main(gpu: str = DEFAULT_GPU, nsight: bool = False, implementation: str = "", use_optimizer_sharding: bool = False):
    gpu = gpu.strip().upper()
    if not gpu or ":" in gpu or "," in gpu:
        raise ValueError("--gpu takes one GPU model, for example H100")
    if implementation and implementation not in IMPLEMENTATIONS:
        raise ValueError("--implementation must be baseline or overlap")

    gpu_request = f"{gpu}:{WORLD_SIZE}"
    if not nsight:
        run.with_options(gpu=gpu_request).remote(implementation or "overlap", use_optimizer_sharding=use_optimizer_sharding)
        return

    selected = (implementation,) if implementation else IMPLEMENTATIONS
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-ddp-" + uuid4().hex[:8]
    output = PROJECT / "benches/nsys_runs" / run_id
    print(f"Nsight reports: {output}\nVolume: {VOLUME_NAME}/{run_id}", flush=True)
    profile.with_options(gpu=gpu_request).remote(selected, run_id, use_optimizer_sharding=use_optimizer_sharding)

    output.mkdir(parents=True, exist_ok=False)
    for mode in selected:
        name = f"{mode}.nsys-rep"
        partial = output / f".{name}.part"
        try:
            with partial.open("wb") as target:
                for chunk in results_volume.read_file(f"/{run_id}/{name}"):
                    target.write(chunk)
            partial.rename(output / name)
        finally:
            partial.unlink(missing_ok=True)
    print(f"Downloaded Nsight reports to {output}")
