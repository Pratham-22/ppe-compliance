# PPE Compliance Vision Pipeline

Industrial **PPE (Personal Protective Equipment) compliance** demo:

1. Fine-tune **RF-DETR** on the [SH17](https://github.com/mugheesahmad/SH17) safety dataset  
2. Run video inference with **ByteTrack** + temporal compliance logic  
3. Query results through an **MCP server** (no re-inference in the agent loop)

```
Video → RF-DETR → ByteTrack (track_id) → PPE association → state machine
                                                      ↓
                              annotated MP4 + analytics JSON → MCP tools → Claude/Cursor
```

## Features

| Layer | What it does |
|-------|----------------|
| **Detection** | RF-DETR Large fine-tuned for person / helmet / safety-vest (17 SH17 classes) |
| **Tracking** | ByteTrack assigns stable worker `track_id`s across frames |
| **Compliance** | Helmet/vest associated via geometry; 15-frame window, 60% ratio threshold |
| **MCP** | Read-only tools over precomputed JSON (`get_site_summary`, `get_worst_offenders`, `explain_worker`, …) |

## Repo layout

```
ppe-compliance/
├── scripts/
│   ├── train_smoke.py / train_full.py   # RF-DETR fine-tune
│   ├── video_infer.py                   # end-to-end video pipeline
│   ├── ppe_compliance.py                # association + state machine
│   ├── export_checkpoint.py             # Lightning ckpt → RF-DETR .pth
│   └── sbatch_*.sh                      # OSC Slurm helpers
├── ppe_mcp/
│   ├── store.py                         # JSON query layer
│   ├── server.py                        # FastMCP tools
│   └── *_config.example.json            # Claude / Cursor wiring
├── outputs/inference/                   # sample annotated video + analytics JSON
├── setup_env.sh
└── requirements.txt
```

## Quick start

### 1. Environment (GPU recommended)

```bash
module load python/3.12   # on OSC Ascend, if available
bash setup_env.sh
source .venv/bin/activate
```

### 2. Data

Download SH17 (Kaggle / upstream repo), then convert:

```bash
python scripts/convert_sh17_to_rfdetr.py
```

### 3. Train

```bash
# smoke test
python scripts/train_smoke.py

# full fine-tune (Slurm on OSC)
sbatch scripts/sbatch_train_rfdetr.sh
```

Export a usable checkpoint:

```bash
python scripts/export_checkpoint.py
```

### 4. Video inference

```bash
# GPU job on OSC
sbatch scripts/sbatch_video_infer.sh

# or locally
python scripts/video_infer.py \
  --video data/videos/your_clip.mp4 \
  --checkpoint outputs/rfdetr_large/checkpoint_epoch44.pth \
  --device cuda
```

Produces:

- `outputs/inference/*_annotated.mp4`
- `outputs/inference/*_analytics.json`

### 5. MCP server

```bash
export PPE_ANALYTICS_JSON=outputs/inference/factory_floor_analytics.json
python -m ppe_mcp.server
```

Wire into Cursor / Claude Desktop using the examples in `ppe_mcp/`.

**Example agent prompts**

- “Give me a site-wide PPE summary.”
- “Who are the 3 worst helmet offenders?”
- “Explain worker #2.”
- “What happened between 5s and 10s?”

## Sample outputs

This repo includes a small demo run under `outputs/inference/` (annotated video + JSON).

### Model weights (not in git)

GitHub rejects files **> 100 MB**, and the fine-tuned checkpoint is ~258 MB, so weights stay out of the repo.

**Recommended:** upload `checkpoint_epoch44.pth` as a [GitHub Release](https://github.com/Pratham-22/ppe-compliance/releases) asset (up to 2 GB each), then download with:

```bash
# after you publish a release named e.g. v0.1
# browser: https://github.com/Pratham-22/ppe-compliance/releases
# or:
curl -L -o outputs/rfdetr_large/checkpoint_epoch44.pth \
  "https://github.com/Pratham-22/ppe-compliance/releases/download/v0.1/checkpoint_epoch44.pth"
```

Alternatives: [Git LFS](https://git-lfs.com) (quota-limited on free accounts) or Hugging Face Hub.

## Notes

- Worker IDs are **ByteTrack track IDs**, not employee names.
- Demo YouTube factory footage can show domain shift vs SH17; prefer clear construction video for demos.
- MCP is intentionally **read-only** over JSON — inference stays on GPU.

## License / data

SH17 and third-party video remain under their original licenses. This code is provided for portfolio / interview demonstration.
