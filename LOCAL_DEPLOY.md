# LTX Trainer Local Deploy

## Start

```bash
./scripts/start-ui.sh
```

Open `http://127.0.0.1:7860`.

## Download models

Set runtime secrets in your shell or `.env`; do not bake them into images.

```bash
export HF_TOKEN=hf_...
HF_DOWNLOAD_WORKERS=16 ./scripts/download-models.sh
```

For a broad official asset download:

```bash
export HF_TOKEN=hf_...
HF_DOWNLOAD_WORKERS=16 .venv/bin/python scripts/download-official-assets.py
./scripts/check-assets.sh
```

For Civitai assets:

```bash
export CIVITAI_TOKEN=...
./scripts/download-civitai.sh "https://civitai.com/api/download/models/12345" models/civitai/file.safetensors
```

## Prepare data

Create `data/dataset.json`, then:

```bash
./scripts/process-dataset.sh data/dataset.json
```

## Docker image

```bash
cp .env.example .env
docker compose -f docker-compose.ltx-trainer.yml build
docker compose -f docker-compose.ltx-trainer.yml up
```

The image contains code and Python dependencies. Models, datasets, runs, cache,
and outputs are mounted as volumes so the image can run on another GPU machine
without embedding private tokens or large weights.
