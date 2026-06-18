# LTX-2 Trainer WebUI

This repository contains a third-party WebUI and job orchestration layer for the LTX-2 Trainer workflow.

It is not the official LTX UI and it does not replace or rewrite the official training core. The WebUI wraps the official scripts and configuration system from the upstream LTX-2 project:

- Upstream project: https://github.com/Lightricks/LTX-2
- Trainer package: `packages/ltx-trainer`
- Official scripts wrapped by this UI: `caption_videos.py`, `serve_captioner.py`, `split_scenes.py`, `process_dataset.py`, `compute_reference.py`, `decode_latents.py`, and `train.py`

## What This Adds

- A local Chinese-first WebUI on `0.0.0.0:7860`
- Dataset scanning, pairing, validation, caption review, preprocessing, config generation, training launch, logging, stopping, and output browsing
- A Mode Registry for the official LTX-2 Trainer modes
- Low-VRAM defaults for RTX 5090 / 32GB-class cards
- GPU task locking so local captioning, preprocessing, and training do not run on the same GPU by default

## What This Does Not Include

- No model weights
- No datasets
- No generated training outputs
- No official training-core modifications
- No claim that this is an official Lightricks UI

## Start

```bash
cd /workspace/proxy/LTX-2
./scripts/start-ui.sh
```

Open:

```text
http://127.0.0.1:7860
```

For service mode, this deployment uses supervisor:

```bash
supervisorctl status ltx-trainer-ui
supervisorctl restart ltx-trainer-ui
```

