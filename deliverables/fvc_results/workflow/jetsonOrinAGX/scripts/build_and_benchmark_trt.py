"""Build TensorRT engines (FP32 + FP16) from the FVC ONNX models and benchmark them.

Uses `trtexec` (shipped with JetPack). Outputs:
  - engines saved under <SENSOR>/trt_engines/<name>_<precision>.engine
  - per-run JSON log + parsed CSV summary under benchmarks/
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path

# scripts/ -> jetsonOrinAGX/ -> project root (where <SENSOR>/onnx_exports/ live)
HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent.parent
BENCH_DIR = HERE.parent / "benchmarks"
TRTEXEC = shutil.which("trtexec") or "/usr/src/tensorrt/bin/trtexec"

# (sensor folder, tile size, in-channels) — tile parsed from the filename suffix `tile<NN>`
MODELS = [
    ("FX10_FX17", 152, 296),
    ("MICA", 304, 10),
]

# bracket the optimisation profile around the natural tile size
SHAPE_BRACKETS = {152: (128, 152, 192), 304: (256, 304, 384)}

PRECISIONS = ["fp32", "fp16"]
WARMUP = 50
ITERATIONS = 200
BATCH = 1


@dataclass
class RunResult:
    sensor: str
    onnx: str
    precision: str
    tile: int
    channels: int
    engine_path: str
    build_seconds: float
    latency_mean_ms: float | None
    latency_median_ms: float | None
    latency_p99_ms: float | None
    throughput_qps: float | None
    gpu_compute_mean_ms: float | None
    log_path: str
    returncode: int


def find_onnx(sensor: str) -> Path:
    matches = sorted((PROJECT_ROOT / sensor / "onnx_exports").glob("*.onnx"))
    if not matches:
        raise FileNotFoundError(f"no ONNX in {sensor}/onnx_exports/")
    return matches[0]


def parse_trtexec_log(text: str) -> dict:
    """Pull median/mean/p99 latency and throughput from a trtexec stdout dump."""
    def num(pat: str) -> float | None:
        m = re.search(pat, text)
        return float(m.group(1)) if m else None

    return {
        "latency_mean_ms": num(r"Latency:.*?mean = ([\d.]+) ms"),
        "latency_median_ms": num(r"Latency:.*?median = ([\d.]+) ms"),
        "latency_p99_ms": num(r"Latency:.*?percentile\(99%\) = ([\d.]+) ms"),
        "throughput_qps": num(r"Throughput: ([\d.]+) qps"),
        "gpu_compute_mean_ms": num(r"GPU Compute Time:.*?mean = ([\d.]+) ms"),
    }


def run_one(sensor: str, tile: int, channels: int, precision: str) -> RunResult:
    onnx_path = find_onnx(sensor)
    engine_dir = PROJECT_ROOT / sensor / "trt_engines"
    engine_dir.mkdir(parents=True, exist_ok=True)
    engine_path = engine_dir / f"{onnx_path.stem}_{precision}.engine"
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    log_path = BENCH_DIR / f"{onnx_path.stem}_{precision}.log"

    lo, opt, hi = SHAPE_BRACKETS[tile]
    shapes_min = f"input:{BATCH}x{channels}x{lo}x{lo}"
    shapes_opt = f"input:{BATCH}x{channels}x{opt}x{opt}"
    shapes_max = f"input:{BATCH}x{channels}x{hi}x{hi}"

    cmd = [
        TRTEXEC,
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        f"--minShapes={shapes_min}",
        f"--optShapes={shapes_opt}",
        f"--maxShapes={shapes_max}",
        f"--shapes={shapes_opt}",
        f"--warmUp={WARMUP * 5}",      # ms
        f"--iterations={ITERATIONS}",
        "--avgRuns=50",
        "--noTF32",
    ]
    if precision == "fp16":
        cmd.append("--fp16")

    print("=" * 88)
    print(f"[{sensor} / {precision}] tile={tile} ch={channels}")
    print(" ".join(cmd))
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.time() - t0
    log_path.write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr)

    metrics = parse_trtexec_log(proc.stdout)
    result = RunResult(
        sensor=sensor,
        onnx=str(onnx_path.relative_to(PROJECT_ROOT)),
        precision=precision,
        tile=opt,
        channels=channels,
        engine_path=str(engine_path.relative_to(PROJECT_ROOT)) if engine_path.exists() else "",
        build_seconds=round(elapsed, 2),
        log_path=str(log_path.relative_to(PROJECT_ROOT)),
        returncode=proc.returncode,
        **metrics,
    )
    print(f"  -> rc={proc.returncode}  build={elapsed:.1f}s  "
          f"median={metrics['latency_median_ms']} ms  qps={metrics['throughput_qps']}")
    return result


def main() -> int:
    if not Path(TRTEXEC).exists():
        print(f"ERROR: trtexec not found at {TRTEXEC}", file=sys.stderr)
        return 2

    results: list[RunResult] = []
    for sensor, tile, channels in MODELS:
        for prec in PRECISIONS:
            results.append(run_one(sensor, tile, channels, prec))

    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    json_path = BENCH_DIR / "trt_benchmark.json"
    csv_path = BENCH_DIR / "trt_benchmark.csv"
    json_path.write_text(json.dumps([asdict(r) for r in results], indent=2))

    import csv
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(results[0]).keys()))
        w.writeheader()
        for r in results:
            w.writerow(asdict(r))

    print(f"\nWrote {json_path}  and  {csv_path}")
    return 0 if all(r.returncode == 0 for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
