# Environment and operations

Cross-cutting setup that applies to every phase: the conda environment, the
Docker/GPU images, and the pre-flight configuration check.

Phase-specific commands live in the per-phase READMEs — see
[docs/REPRODUCTION.md](REPRODUCTION.md) for the full driver-script map.

### Environment

Create the conda environment:

```bash
conda env create -f environment.yml
conda activate fvc_function
```

To clone this environment on another machine:

```bash
micromamba env create -n fvc_function -f environment.yml
micromamba activate fvc_function
```

### Docker

For this project, containerising the whole environment is better than containerising only the model entrypoint because the training stack depends on CUDA, GDAL/rasterio/geopandas, and external data paths under `/data`. The recommended workflow is the Compose/ForestFormer3D-style workflow: build the image, start a persistent GPU dev container, then enter it with `docker exec`.

Build the image from the repository root:

```bash
docker compose -f docker-compose.gpu.yml build
```

Start the persistent dev container. On Brev, if your data will live under `/data/fvc_function`, pass it as `HOST_DATA_ROOT`; inside Docker it is mounted at `/media/laura/8402326D023263F8` so the existing scripts keep working.

```bash
HOST_DATA_ROOT=/data/fvc_function \
docker compose -f docker-compose.gpu.yml up -d fvc-dev
```

Enter the running container:

```bash
docker exec -it fvc-function-container /bin/bash
```

Inside the container:

```bash
cd /workspace
python phase_3_models/unet_site_models/validate_setup.py
```

If `/data/fvc_function` is not populated yet, validation is expected to fail on missing paths under `/media/laura/8402326D023263F8/calperumResearch/...`. Populate the matching host tree under `/data/fvc_function/calperumResearch/...` before training.

The previous/manual `docker run --rm --gpus all ...` deployment style still works for one-off commands, but Compose is preferred because it preserves the GPU settings, mount paths, shared memory, and container name used by the documented workflow. See [README_DOCKER.md](../README_DOCKER.md) for the full Docker/Brev command set.

### Validate configuration

Run the configuration checks (model instantiation, forward pass, paths):

```bash
python phase_3_models/unet_site_models/validate_setup.py
```

