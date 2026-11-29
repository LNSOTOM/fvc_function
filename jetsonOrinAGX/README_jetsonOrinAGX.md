# FVC Function — ONNX → TensorRT on Jetson Orin

Operational-feasibility pipeline for the band-aware FVC segmentation models: take the trained PyTorch exports, build TensorRT engines on a Jetson AGX Orin (JetPack 6.x), and benchmark inference latency / throughput in FP32 and FP16.

In plain terms, `trtexec` is the official TensorRT CLI used here to compile exported ONNX models into serialized TensorRT engines, then measure latency and throughput on the Jetson. [scripts/trt_runner.py](scripts/trt_runner.py) then loads those saved `.engine` files and runs inference from Python.

This workflow converts the trained PyTorch models to ONNX, then builds and benchmarks TensorRT engines on Jetson using `trtexec`. It does not implement the direct Torch-TensorRT PyTorch-to-TensorRT path; the TensorRT work goes through ONNX plus Polygraphy precision debugging.

## Contents

```
fvc_function/
├── FX10_FX17/
│   ├── onnx_exports/               # hyperspectral ONNX export, 296 bands, 152² tile
│   └── trt_engines/                # generated FX10_FX17 TRT engines; device/TRT-specific
├── MICA/
│   ├── onnx_exports/               # multispectral ONNX export, 10 bands, 304² tile
│   └── trt_engines/                # generated MICA TRT engines; device/TRT-specific
├── phase_3_models/unet_site_models/
│   └── export_parity_references.py # workstation-side PyTorch reference export
└── jetsonOrinAGX/                  # Jetson-specific TensorRT workflow
    ├── scripts/
    │   ├── inspect_onnx.py                # graph metadata report
    │   ├── build_and_benchmark_trt.py     # trtexec build + latency benchmark
    │   ├── trt_runner.py                  # lightweight TensorRT inference wrapper for parity
    │   ├── polygraphy_parity_loader.py    # Polygraphy real-input loader from parity_references/
    │   ├── benchmark_torch_tensorrt_mica.py # optional direct PyTorch -> TensorRT experiment
    │   └── trt_force_last_layers_fp32.py  # Polygraphy postprocess: force last N TRT layers FP32
    ├── notebooks/
    │   ├── 01_inspect_onnx.ipynb          # interactive graph inspection
    │   ├── 02_trt_benchmark.ipynb         # benchmark tables/plots, including Polygraphy engines
    │   └── 03_trt_parity.ipynb            # PyTorch/ONNXRT/TRT parity and NaN diagnostics
    ├── parity_references/          # copied from workstation; real *_input.npy and PT logits
    ├── benchmarks/                 # generated trtexec/Polygraphy logs and benchmark CSV/JSON
    └── paper_figures/              # generated CSV/LaTeX tables and parity figures
```

## Workflow map: which file is used where

| Step | Purpose | Main scripts / notebooks | Main outputs |
|---|---|---|---|
| 1 | Environment setup | shell commands in this README | `~/envs/fvc_onnx` with ONNX, Polygraphy, TensorRT bindings |
| 2 | Shell activation | shell commands in this README | active `fvc_onnx`, `trtexec` on `PATH` |
| 3 | ONNX inspection | [scripts/inspect_onnx.py](scripts/inspect_onnx.py), [notebooks/01_inspect_onnx.ipynb](notebooks/01_inspect_onnx.ipynb) | graph metadata, op histograms, shape checks |
| 4 | Build and benchmark baseline engines | [scripts/build_and_benchmark_trt.py](scripts/build_and_benchmark_trt.py), `/usr/src/tensorrt/bin/trtexec` | `<SENSOR>/trt_engines/*_{fp32,fp16}.engine`, `benchmarks/trt_benchmark.{json,csv}` |
| 5 | Analyse speed | [notebooks/02_trt_benchmark.ipynb](notebooks/02_trt_benchmark.ipynb) | latency/throughput tables and plots, including valid Polygraphy FP16 rows |
| 6 | Lock Jetson clocks | `nvpmodel`, `jetson_clocks` | stable benchmark conditions |
| 7 | Export/copy parity references | [phase_3_models/unet_site_models/export_parity_references.py](../phase_3_models/unet_site_models/export_parity_references.py), `rsync` | `jetsonOrinAGX/parity_references/<SENSOR>/*_{input,logits_pt,argmax_pt}.npy` |
| 8 | Run parity and NaN diagnostics | [notebooks/03_trt_parity.ipynb](notebooks/03_trt_parity.ipynb), [scripts/trt_runner.py](scripts/trt_runner.py) | parity rows, finite/NaN fractions, `paper_figures/table3_trt_parity.*` |
| 9 | Debug FP16 precision | `polygraphy debug precision`, [scripts/polygraphy_parity_loader.py](scripts/polygraphy_parity_loader.py), [scripts/trt_force_last_layers_fp32.py](scripts/trt_force_last_layers_fp32.py) | `*_fp16_polydebug*.engine`, Polygraphy replay/validation logs |
| 10 | Optional direct Torch-TensorRT experiment | [scripts/benchmark_torch_tensorrt_mica.py](scripts/benchmark_torch_tensorrt_mica.py) | MICA Torch-TensorRT FP16 parity/latency JSON + CSV |
| 11 | Archive Jetson outputs | `tar`, `scp` | `jetsonOrinAGX_export_*.tar.gz` |

## Hardware / software

| Component | Version |
|---|---|
| Device | Jetson AGX Orin |
| JetPack | 6.x (L4T R36.4.7) |
| CUDA | 12.6 (driver) |
| TensorRT | 10.3.0 (system, via JetPack) |
| Python | 3.10.12 (system) |

## 1. One-time environment setup

```bash
# venv that inherits JetPack's system tensorrt / cuda
python3 -m venv --system-site-packages ~/envs/fvc_onnx
source ~/envs/fvc_onnx/bin/activate
pip install --upgrade pip wheel setuptools

# host tooling
pip install onnx onnxsim polygraphy

# force-install into venv (system pandas/matplotlib are too old for numpy 2.x)
pip install -U --ignore-installed numpy pandas matplotlib
```

For the optional direct Torch-TensorRT experiment, the upstream Torch-TensorRT
installation guide lists:

```bash
python -m pip install torch torch-tensorrt tensorrt
```

On Jetson, make sure the installed PyTorch, Torch-TensorRT, TensorRT, CUDA, and
JetPack builds match. If compatible aarch64 wheels are unavailable for the active
JetPack release, use the Torch-TensorRT JetPack-specific install/build path
instead of replacing the working ONNX environment blindly.

Verify:

```bash
python -c "import onnx, pandas, matplotlib; import tensorrt as trt; print('trt', trt.__version__)"
/usr/src/tensorrt/bin/trtexec --help | head -2
```

Verify the optional Torch-TensorRT environment separately:

```bash
python -c "import torch, torch_tensorrt; print('torch', torch.__version__, 'torch_tensorrt', torch_tensorrt.__version__)"
```

## 2. Activate the env (every new shell)

```bash
source ~/envs/fvc_onnx/bin/activate
export PATH=/usr/src/tensorrt/bin:$PATH
cd ~/projects/fvc_function
```

## 3. Inspect the ONNX graphs

If the Jetson has only the external-weight sidecars (`*.onnx.data`) and the
small ONNX graph files are missing, copy both files from the local Windows
workstation before inspecting or building TensorRT engines. Run these commands
from local Windows PowerShell, not from the Jetson SSH shell:

```powershell
Get-ChildItem "E:\calperumResearch\model_paths\checkpoints\FX10_FX17_215_trim_aug_spec_transformer_weights_s152\onnx_exports\block_1_epoch_67_fx10_fx17_215_trim_aug_spec_transformer_weights_s152_tile152.onnx*"
scp "E:\calperumResearch\model_paths\checkpoints\FX10_FX17_215_trim_aug_spec_transformer_weights_s152\onnx_exports\block_1_epoch_67_fx10_fx17_215_trim_aug_spec_transformer_weights_s152_tile152.onnx*" guest@global.stg.ga.launchpad.nvidia.com:/home/guest/projects/fvc_function/FX10_FX17/onnx_exports/

Get-ChildItem "E:\calperumResearch\model_paths\checkpoints\MICA_aug_spec_transformer_weights_s304_crop608_robust\onnx_exports\block_2_epoch_79_mica_aug_spec_transformer_weights_tile304.onnx*"
scp "E:\calperumResearch\model_paths\checkpoints\MICA_aug_spec_transformer_weights_s304_crop608_robust\onnx_exports\block_2_epoch_79_mica_aug_spec_transformer_weights_tile304.onnx*" guest@global.stg.ga.launchpad.nvidia.com:/home/guest/projects/fvc_function/MICA/onnx_exports/
```

If using Git Bash instead of PowerShell, replace the local `E:\...` paths with
`/e/...`. The source paths must be run on the workstation where the `E:` drive
exists; they will fail from a `guest@jetson-agx-orin-1` prompt.

Verify on the Jetson:

```bash
ls -lh /home/guest/projects/fvc_function/FX10_FX17/onnx_exports/
ls -lh /home/guest/projects/fvc_function/MICA/onnx_exports/
```

```bash
python jetsonOrinAGX/scripts/inspect_onnx.py
```

Or open [jetsonOrinAGX/notebooks/01_inspect_onnx.ipynb](notebooks/01_inspect_onnx.ipynb).

Reports: opset, IR version, input/output shapes, dynamic axes, op-type histogram, weight precision.

## 4. Build TensorRT engines + benchmark (FP32 → FP16)

```bash
python jetsonOrinAGX/scripts/build_and_benchmark_trt.py
```

Produces, for each `(sensor, precision)`:
- `<SENSOR>/trt_engines/<name>_<precision>.engine`
- `jetsonOrinAGX/benchmarks/<name>_<precision>.log` (full `trtexec` stdout)
- `jetsonOrinAGX/benchmarks/trt_benchmark.{json,csv}` (parsed summary)

Current MICA engines under `MICA/trt_engines/` include final outputs plus a few debug artifacts:

| Engine | Used for | Status |
|---|---|---|
| `block_2_epoch_79_mica_aug_spec_transformer_weights_tile304_fp32.engine` | FP32 TensorRT baseline in benchmark and parity notebooks | valid |
| `block_2_epoch_79_mica_aug_spec_transformer_weights_tile304_fp16.engine` | pure FP16 speed baseline and failure comparison | invalid: NaN logits |
| `block_2_epoch_79_mica_aug_spec_transformer_weights_tile304_fp16_polydebug317.engine` | validated mixed FP16/FP32 Polygraphy engine in benchmark and parity notebooks | valid |
| `block_2_epoch_79_mica_aug_spec_transformer_weights_tile304_fp16_mixed.engine` | manual mixed-precision debug comparison in parity notebook | invalid: failed NaN validation |
| `block_2_epoch_79_mica_aug_spec_transformer_weights_tile304_fp16_lowopt.engine` | disposable debug artifact from a builder-optimization-level-0 FP16 test; not used by current notebooks | invalid: failed NaN validation |

To rebuild a single combination directly with `trtexec`:

```bash
# MICA FP16 (304 tile, 10 channels)
trtexec \
  --onnx=MICA/onnx_exports/block_2_epoch_79_mica_aug_spec_transformer_weights_tile304.onnx \
  --saveEngine=MICA/trt_engines/block_2_epoch_79_mica_aug_spec_transformer_weights_tile304_fp16.engine \
  --minShapes=input:1x10x256x256 \
  --optShapes=input:1x10x304x304 \
  --maxShapes=input:1x10x384x384 \
  --shapes=input:1x10x304x304 \
  --fp16 --noTF32 \
  --warmUp=250 --iterations=200 --avgRuns=50
```

```bash
# FX10_FX17 FP16 (152 tile, 296 channels)
trtexec \
  --onnx=FX10_FX17/onnx_exports/block_1_epoch_67_fx10_fx17_215_trim_aug_spec_transformer_weights_s152_tile152.onnx \
  --saveEngine=FX10_FX17/trt_engines/fx_fp16.engine \
  --minShapes=input:1x296x128x128 \
  --optShapes=input:1x296x152x152 \
  --maxShapes=input:1x296x192x192 \
  --shapes=input:1x296x152x152 \
  --fp16 --noTF32 \
  --warmUp=250 --iterations=200 --avgRuns=50
```

Drop `--fp16` for an FP32 baseline. Add `--best` to let TRT pick per-layer precision from {FP32, FP16, INT8} (INT8 also needs `--int8 --calib=<cache>`).

## 5. Analyse the benchmark

Open [jetsonOrinAGX/notebooks/02_trt_benchmark.ipynb](notebooks/02_trt_benchmark.ipynb) — reads `jetsonOrinAGX/benchmarks/trt_benchmark.csv`, builds a tidy summary, computes the FP16 speedup, and plots latency / throughput per model.

## 6. Maximise Jetson performance (optional, recommended before publishing numbers)

```bash
sudo nvpmodel -m 0       # max power mode (MAXN on AGX Orin)
sudo jetson_clocks       # lock GPU/CPU/EMC clocks to max
# ... benchmark ...
sudo jetson_clocks --restore   # revert
```

## 7. Transfer parity references and paper artefacts

Generate the FX10_FX17 parity references on the workstation that has the `.pth` checkpoint and raster tiles:

```bash
LD_PRELOAD=/home/laura/.local/share/mamba/envs/fvc_function/lib/libjpeg.so.8:/home/laura/.local/share/mamba/envs/fvc_function/lib/libtiff.so.6 \
LD_LIBRARY_PATH=/home/laura/.local/share/mamba/envs/fvc_function/lib \
SENSOR_PROFILE=fx10_fx17_215_trim_aug_spec_transformer_weights_s152 \
USE_SPECTRAL_TRANSFORMER=1 \
FVC_DETECTED_CHANNELS=296 \
/home/laura/.local/share/mamba/envs/fvc_function/bin/python \
  phase_3_models/unet_site_models/export_parity_references.py \
    --checkpoint /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/FX10_FX17_215_trim_aug_spec_transformer_weights_s152/block_1_epoch_67.pth \
    --sensor FX10_FX17 --tile-size 152 --channels 296 \
    --num-random 0 --num-tiles 5 \
    --tile-glob '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_152_crop304_ov76/hyspec/FX10_FX17_215_trim_envi_152_crop304_ov76/*.dat'
```

Generate the MICA parity references from the same workstation:

```bash
LD_PRELOAD=/home/laura/.local/share/mamba/envs/fvc_function/lib/libjpeg.so.8:/home/laura/.local/share/mamba/envs/fvc_function/lib/libtiff.so.6 \
LD_LIBRARY_PATH=/home/laura/.local/share/mamba/envs/fvc_function/lib \
SENSOR_PROFILE=mica_aug_spec_transformer_weights \
USE_SPECTRAL_TRANSFORMER=1 \
FVC_DETECTED_CHANNELS=10 \
/home/laura/.local/share/mamba/envs/fvc_function/bin/python \
  phase_3_models/unet_site_models/export_parity_references.py \
    --checkpoint /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/MICA_aug_spec_transformer_weights_s304_crop608_robust/block_2_epoch_79.pth \
    --sensor MICA --tile-size 304 --channels 10 \
    --num-random 0 --num-tiles 5 \
    --tile-glob '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_304_crop608_ov152/multispec/res_05/raw/tiles_multispectral_int16_envi_304_crop608_ov152/*.dat'
```

Upload the workstation-generated parity references to the Jetson before running [jetsonOrinAGX/notebooks/03_trt_parity.ipynb](notebooks/03_trt_parity.ipynb):

```bash
ls /mnt/e/calperumResearch/jetsonOrinAGX/parity_references/   # confirm MICA/ and FX10_FX17/ are there

rsync -rltDvh --no-perms --no-owner --no-group --omit-dir-times --delete \
  -e "ssh -p 11863" \
  /mnt/e/calperumResearch/jetsonOrinAGX/parity_references/ \
  guest@global.stg.ga.launchpad.nvidia.com:~/projects/fvc_function/jetsonOrinAGX/parity_references/
```

## 8. Diagnose FP16 NaN collapse with Polygraphy

Pure TensorRT FP16 engines can benchmark successfully but still produce invalid logits. In the parity notebook this showed up as `nan_fraction=1.0` and `valid_pixel_fraction=0.0`; a raw `argmax` over all-NaN logits then looked like a BE/class-0 collapse.

Polygraphy did not change the ONNX model weights. It fixed the runtime path by **bisecting TensorRT layer precision**: build an FP16 engine, force a suffix of TensorRT layers back to FP32, run a real parity input, and mark the iteration as passing only when `--validate` sees no NaN/Inf at the output. The smallest passing suffix is then rebuilt as a deployable mixed FP16/FP32 engine.

Use the real parity loader so the diagnostic runs on the same saved `*_input.npy` samples used by [notebooks/03_trt_parity.ipynb](notebooks/03_trt_parity.ipynb):

```bash
cd ~/projects/fvc_function
source ~/envs/fvc_onnx/bin/activate
```

Important: Polygraphy's `--check` command is launched without a shell, so pass environment variables with `/usr/bin/env`. Do not write `POLY_SENSOR=MICA polygraphy ...` directly after `--check`; Polygraphy will treat `POLY_SENSOR=MICA` as the executable name.

### MICA result: last 317 TensorRT layers in FP32

Run the precision bisection:

```bash
mkdir -p jetsonOrinAGX/benchmarks/polygraphy_debug_precision_mica

/home/guest/envs/fvc_onnx/bin/polygraphy debug precision \
  MICA/onnx_exports/block_2_epoch_79_mica_aug_spec_transformer_weights_tile304.onnx \
  --fp16 \
  --precision float32 \
  --mode bisect \
  --dir reverse \
  --trt-min-shapes input:[1,10,304,304] \
  --trt-opt-shapes input:[1,10,304,304] \
  --trt-max-shapes input:[1,10,304,304] \
  --builder-optimization-level 0 \
  --data-loader-script jetsonOrinAGX/scripts/polygraphy_parity_loader.py \
  --art-dir jetsonOrinAGX/benchmarks/polygraphy_debug_precision_mica \
  --save-debug-replay jetsonOrinAGX/benchmarks/polygraphy_debug_precision_mica/replay.json \
  --check \
    /usr/bin/env POLY_PROJECT_ROOT=/home/guest/projects/fvc_function POLY_SENSOR=MICA \
    /home/guest/envs/fvc_onnx/bin/polygraphy run polygraphy_debug.engine \
      --model-type engine \
      --trt \
      --data-loader-script jetsonOrinAGX/scripts/polygraphy_parity_loader.py \
      --validate \
      --fail-fast
```

Verified result on this Jetson/TensorRT 10.3.0 setup:

- `last 316` layers in FP32: failed with NaN logits.
- `last 317` layers in FP32: passed.
- Saved engine: `MICA/trt_engines/block_2_epoch_79_mica_aug_spec_transformer_weights_tile304_fp16_polydebug317.engine`.

## 9b. Optional: test direct Torch-TensorRT for MICA

To answer whether the direct PyTorch -> TensorRT path improves MICA FP16, use [scripts/benchmark_torch_tensorrt_mica.py](scripts/benchmark_torch_tensorrt_mica.py). This is an experiment, not the main deployment path. It loads the MICA PyTorch checkpoint, compiles the model with Torch-TensorRT, runs the saved MICA parity references, and writes latency plus finite/NaN parity metrics to `jetsonOrinAGX/benchmarks/torch_tensorrt/`.

Install a Torch-TensorRT build that matches the Jetson JetPack, CUDA, TensorRT, and PyTorch versions, then run:

Copy the MICA PyTorch checkpoint from the local Windows workstation to the Jetson first:

```powershell
scp -P 11863 `
  "E:\calperumResearch\model_paths\checkpoints\MICA_aug_spec_transformer_weights_s304_crop608_robust\block_2_epoch_79.pth" `
  guest@global.stg.ga.launchpad.nvidia.com:/home/guest/projects/fvc_function/MICA/pytorch_checkpoints/block_2_epoch_79.pth
```

Then run the pure FP16 Torch-TensorRT test on the Jetson:

```bash
cd ~/projects/fvc_function
source ~/envs/fvc_onnx/bin/activate

SENSOR_PROFILE=mica_aug_spec_transformer_weights \
USE_SPECTRAL_TRANSFORMER=1 \
FVC_DETECTED_CHANNELS=10 \
python jetsonOrinAGX/scripts/benchmark_torch_tensorrt_mica.py \
  --checkpoint /home/guest/projects/fvc_function/MICA/pytorch_checkpoints/block_2_epoch_79.pth \
  --precision fp16 \
  --ir dynamo
```

Also run the mixed FP16/FP32 Torch-TensorRT test, which lets TensorRT choose
between FP16 and FP32 kernels and uses FP32 accumulation where supported:

```bash
SENSOR_PROFILE=mica_aug_spec_transformer_weights \
USE_SPECTRAL_TRANSFORMER=1 \
FVC_DETECTED_CHANNELS=10 \
python jetsonOrinAGX/scripts/benchmark_torch_tensorrt_mica.py \
  --checkpoint /home/guest/projects/fvc_function/MICA/pytorch_checkpoints/block_2_epoch_79.pth \
  --precision mixed \
  --use-fp32-acc \
  --ir dynamo
```

For a Polygraphy-like Torch-TensorRT isolation test, leave suspect modules in
PyTorch while compiling the rest of the graph to TensorRT. This does not force
individual TensorRT layers to FP32 like Polygraphy, but it can identify whether
keeping a module outside TensorRT avoids NaN logits:

```bash
SENSOR_PROFILE=mica_aug_spec_transformer_weights \
USE_SPECTRAL_TRANSFORMER=1 \
FVC_DETECTED_CHANNELS=10 \
python jetsonOrinAGX/scripts/benchmark_torch_tensorrt_mica.py \
  --checkpoint /home/guest/projects/fvc_function/MICA/pytorch_checkpoints/block_2_epoch_79.pth \
  --precision fp16 \
  --torch-executed-modules core_model.spectral_transformer \
  --ir dynamo
```

Treat the result as useful only if `nan_fraction=0.0`, `valid_pixel_fraction=1.0`, parity against the saved PyTorch logits is acceptable, and latency beats the valid FP32 or `fp16_polydebug317` TensorRT engines.

Build the deployable mixed engine from that threshold:

```bash
POLY_PROJECT_ROOT=$PWD \
POLY_SENSOR=MICA \
POLY_FORCE_LAST_N=317 \
/home/guest/envs/fvc_onnx/bin/polygraphy run \
  MICA/onnx_exports/block_2_epoch_79_mica_aug_spec_transformer_weights_tile304.onnx \
  --trt \
  --fp16 \
  --precision-constraints obey \
  --trt-min-shapes input:[1,10,304,304] \
  --trt-opt-shapes input:[1,10,304,304] \
  --trt-max-shapes input:[1,10,304,304] \
  --input-shapes input:[1,10,304,304] \
  --builder-optimization-level 0 \
  --trt-network-postprocess-script jetsonOrinAGX/scripts/trt_force_last_layers_fp32.py \
  --data-loader-script jetsonOrinAGX/scripts/polygraphy_parity_loader.py \
  --validate \
  --fail-fast \
  --save-engine MICA/trt_engines/block_2_epoch_79_mica_aug_spec_transformer_weights_tile304_fp16_polydebug317.engine \
  --log-file jetsonOrinAGX/benchmarks/polygraphy_mica_fp16_polydebug317_validate.log
```

The helper script skips TensorRT shape/int64 bookkeeping layers and only forces floating-output layers to FP32.

### FX10_FX17 result: last 1 TensorRT layer in FP32

Run the precision bisection with the fixed parity profile:

```bash
mkdir -p jetsonOrinAGX/benchmarks/polygraphy_debug_precision_fx10_fx17

/home/guest/envs/fvc_onnx/bin/polygraphy debug precision \
  FX10_FX17/onnx_exports/block_1_epoch_67_fx10_fx17_215_trim_aug_spec_transformer_weights_s152_tile152.onnx \
  --fp16 \
  --precision float32 \
  --mode bisect \
  --dir reverse \
  --trt-min-shapes input:[1,296,152,152] \
  --trt-opt-shapes input:[1,296,152,152] \
  --trt-max-shapes input:[1,296,152,152] \
  --builder-optimization-level 0 \
  --data-loader-script jetsonOrinAGX/scripts/polygraphy_parity_loader.py \
  --art-dir jetsonOrinAGX/benchmarks/polygraphy_debug_precision_fx10_fx17 \
  --save-debug-replay jetsonOrinAGX/benchmarks/polygraphy_debug_precision_fx10_fx17/replay.json \
  --check \
    /usr/bin/env POLY_PROJECT_ROOT=/home/guest/projects/fvc_function POLY_SENSOR=FX10_FX17 \
    /home/guest/envs/fvc_onnx/bin/polygraphy run polygraphy_debug.engine \
      --model-type engine \
      --trt \
      --data-loader-script jetsonOrinAGX/scripts/polygraphy_parity_loader.py \
      --validate \
      --fail-fast
```

Verified result on this Jetson/TensorRT 10.3.0 setup:

- `last 1` TensorRT layer in FP32: passed.
- Saved engine: `FX10_FX17/trt_engines/block_1_epoch_67_fx10_fx17_215_trim_aug_spec_transformer_weights_s152_tile152_fp16_polydebug1.engine`.

Build the deployable mixed engine:

```bash
POLY_PROJECT_ROOT=$PWD \
POLY_SENSOR=FX10_FX17 \
POLY_FORCE_LAST_N=1 \
/home/guest/envs/fvc_onnx/bin/polygraphy run \
  FX10_FX17/onnx_exports/block_1_epoch_67_fx10_fx17_215_trim_aug_spec_transformer_weights_s152_tile152.onnx \
  --trt \
  --fp16 \
  --precision-constraints obey \
  --trt-min-shapes input:[1,296,152,152] \
  --trt-opt-shapes input:[1,296,152,152] \
  --trt-max-shapes input:[1,296,152,152] \
  --input-shapes input:[1,296,152,152] \
  --builder-optimization-level 0 \
  --trt-network-postprocess-script jetsonOrinAGX/scripts/trt_force_last_layers_fp32.py \
  --data-loader-script jetsonOrinAGX/scripts/polygraphy_parity_loader.py \
  --validate \
  --fail-fast \
  --save-engine FX10_FX17/trt_engines/block_1_epoch_67_fx10_fx17_215_trim_aug_spec_transformer_weights_s152_tile152_fp16_polydebug1.engine \
  --log-file jetsonOrinAGX/benchmarks/polygraphy_fx10_fx17_fp16_polydebug1_validate.log
```

After building either engine, rerun [notebooks/03_trt_parity.ipynb](notebooks/03_trt_parity.ipynb). The notebook registers these engines as separate backends (`trt_fp16_polydebug1`, `trt_fp16_polydebug317`) so the original failing FP16 rows remain visible beside the corrected mixed-precision rows.

The current validated parity rows are:

| Sensor | Backend | Finite fraction | NaN fraction | Argmax agreement | Mean IoU |
|---|---|---:|---:|---:|---:|
| FX10_FX17 | `trt_fp16_polydebug1` | 1.0000 | 0.0000 | 99.9636% | 0.9991 |
| MICA | `trt_fp16_polydebug317` | 1.0000 | 0.0000 | 99.9933% | 0.9998 |

These thresholds are specific to this parsed TensorRT network, fixed input profile, JetPack/TensorRT version, and builder settings. If any of those change, rerun `polygraphy debug precision` and regenerate the parity table.

## 9. Archive Jetson outputs

After rebuilding engines, rerunning notebooks, and generating `jetsonOrinAGX/paper_figures/`, archive the Jetson outputs plus TensorRT engines on the Jetson:

```bash
cd ~/projects/fvc_function
tar -czf jetsonOrinAGX_export_20260601.tar.gz \
  jetsonOrinAGX \
  FX10_FX17/trt_engines \
  MICA/trt_engines
ls -lh jetsonOrinAGX_export_20260601.tar.gz
```

Pull the archive back to the local machine and extract it inside the local `fvc_function` checkout:

```bash
cd /mnt/e/calperumResearch/fvc_function
scp -P 11863 guest@global.stg.ga.launchpad.nvidia.com:/home/guest/projects/fvc_function/jetsonOrinAGX_export_20260601.tar.gz .
tar -xzf jetsonOrinAGX_export_20260601.tar.gz
```

### Full export: MICA + FX10_FX17 + jetsonOrinAGX in one archive

To pull the complete `MICA/`, `FX10_FX17/`, and `jetsonOrinAGX/` folders (not just `trt_engines/`) in a single transfer, build one archive on the Jetson:

```bash
cd ~/projects/fvc_function
tar -czf fvc_function_export_$(date +%Y%m%d).tar.gz \
  MICA \
  FX10_FX17 \
  jetsonOrinAGX
ls -lh fvc_function_export_$(date +%Y%m%d).tar.gz
```

Pull the archive to the local machine and extract it inside the local `fvc_function` checkout.

PowerShell (Windows):

```powershell
cd "E:\calperumResearch\fvc_function"
scp -P 11863 guest@global.stg.ga.launchpad.nvidia.com:/home/guest/projects/fvc_function/fvc_function_export_20260630.tar.gz .
tar -xzf fvc_function_export_20260630.tar.gz
```

Bash (Linux / WSL / Git Bash):

```bash
cd /mnt/e/calperumResearch/fvc_function
scp -P 11863 guest@global.stg.ga.launchpad.nvidia.com:/home/guest/projects/fvc_function/fvc_function_export_20260630.tar.gz .
tar -xzf fvc_function_export_20260630.tar.gz
```

If the transfer drops, resume it with `rsync` instead of restarting `scp`:

```bash
rsync -e "ssh -p 11863" --partial --progress \
  guest@global.stg.ga.launchpad.nvidia.com:/home/guest/projects/fvc_function/fvc_function_export_20260630.tar.gz .
```

Substitute the real date suffix from the `tar` step for `20260630` in the `scp`/`rsync` filenames.

## Notes

- ONNX exports use **external weights** (`.onnx.data` sidecar, ~125 MB each); keep both files together.
- Both models are exported in **FP32**; `--fp16` casts on the fly when building the engine.
- Engines are tied to the device + TRT version. Rebuild on the target Jetson; archive/copy them for reproducibility, but do not expect them to run on other devices or TRT versions.
- Build engines with `--noTF32` for reproducible FP32 parity. Avoid `--useCudaGraph --noDataTransfers` during engine builds; keep benchmark-only flags separate from validated parity engines.
