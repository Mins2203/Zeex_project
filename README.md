# ZEEX CCTV — Multi-camera Face Recognition (EC2)

This project runs YOLOv8 face + person detection and SFace recognition on N
RTSP CCTV streams in parallel, writes per-row CSV logs and alert snapshots
locally, and mirrors them to S3. The frontend is a Next.js viewer with
admin/viewer roles and a camera selector.

```
zeex_aws_cctv_deploy/
├── backend/
│   ├── api.py                  # FastAPI app + lifecycle wiring
│   ├── auth.py                 # JWT + users.json
│   ├── config_loader.py
│   ├── config.example.yaml     # Template; copy to config.yaml locally
│   ├── encode_faces.py         # Build encodings.pkl
│   ├── face_pipeline.py        # YOLO/SFace primitives
│   ├── recognizer.py           # Per-camera frame compute
│   ├── requirements.txt
│   ├── users.example.json      # Template; copy to users.json locally
│   ├── cameras/                # CameraWorker, RTSPSource, Registry
│   ├── sinks/                  # CSVWriter, S3Sync
│   ├── scheduler/              # Per-camera time windows
│   └── models/                 # PLACE .pt + SFace .onnx HERE
└── frontend/
    ├── app/{login,viewer,admin}/page.tsx
    └── lib/api.ts
└── deploy/
    ├── setup.sh                # One-shot EC2 install
    ├── nginx.conf
    ├── zeex-backend.service
    ├── zeex-frontend.service
    ├── iam-policy.json         # Minimal S3 policy
    └── s3-lifecycle.json
```

---

## What you must upload to the EC2 yourself

Before starting, you must place these files (they are NOT in this repo):

```
backend/models/yolov8n-face.pt
backend/models/yolov8n.pt
backend/models/face_recognition_sface_2021dec.onnx
backend/encodings.pkl
```

The committed repo intentionally excludes installed libraries, caches, local
secrets, model weights, and generated face encodings. Copy
`backend/config.example.yaml` to `backend/config.yaml`, copy
`backend/users.example.json` to `backend/users.json`, then edit the local files.

You can either:
- Copy them from your existing `zeex-face-recognition-v2/backend/` folder, or
- Re-generate `encodings.pkl` on the EC2 itself using `encode_faces.py` (see below).

When new workers are added later, just regenerate `encodings.pkl` and overwrite
the file in place, then `sudo systemctl restart zeex-backend`.

---

## Deploy steps (EC2 — Ubuntu 22.04, t3.xlarge)

### 1) Provision

You said you already have a t3.xlarge — ensure:
- Security group **inbound**: TCP 22 (SSH), TCP 80 (HTTP), TCP 443 (HTTPS).
- IAM role attached with the policy in `deploy/iam-policy.json` (after you create the S3 bucket).
- At least **30 GB EBS** disk (models + logs + snapshots).

### 2) Create the S3 bucket (one-time, from your laptop or CloudShell)

```bash
aws s3api create-bucket \
  --bucket zeex-logs-<unique-suffix> \
  --region ap-south-1 \
  --create-bucket-configuration LocationConstraint=ap-south-1

# Set lifecycle (edit deploy/s3-lifecycle.json with the right bucket name first if needed)
aws s3api put-bucket-lifecycle-configuration \
  --bucket zeex-logs-<unique-suffix> \
  --lifecycle-configuration file://deploy/s3-lifecycle.json
```

Then update `backend/config.yaml`:

```yaml
globals:
  aws:
    enabled: true
    region: ap-south-1
    s3_bucket: zeex-logs-<unique-suffix>
```

### 3) Upload this project to the EC2

From your machine:

```powershell
# Replace <KEY>.pem and <EC2_IP>
scp -i <KEY>.pem -r zeex_aws_cctv_deploy ubuntu@<EC2_IP>:/tmp/
ssh -i <KEY>.pem ubuntu@<EC2_IP> 'sudo mv /tmp/zeex_aws_cctv_deploy /opt/zeex && sudo chown -R ubuntu:ubuntu /opt/zeex'
```

Then upload model files into `/opt/zeex/backend/models/` and `encodings.pkl` into `/opt/zeex/backend/`:

```powershell
scp -i <KEY>.pem yolov8n-face.pt yolov8n.pt face_recognition_sface_2021dec.onnx \
  ubuntu@<EC2_IP>:/opt/zeex/backend/models/
scp -i <KEY>.pem encodings.pkl ubuntu@<EC2_IP>:/opt/zeex/backend/
```

### 4) Edit `backend/config.yaml` on the EC2

```bash
ssh -i <KEY>.pem ubuntu@<EC2_IP>
sudo nano /opt/zeex/backend/config.yaml
```

Key things to change before the first run:
- `globals.auth.jwt_secret` → set a long random string (e.g. `python3 -c "import secrets; print(secrets.token_hex(32))"`)
- `globals.aws.enabled: true` + `s3_bucket: <your-bucket>` if you want S3 mirroring
- `globals.schedule.timezone: Asia/Kolkata` (or your timezone)
- `cameras:` — set `enabled: true` only on the cameras you want auto-started; cap is `limits.max_concurrent_cameras` (default 4)
- `recognition_defaults.yolo_imgsz: 640` is safe for t3.xlarge; raise on GPU.

### 5) Replace default passwords

```bash
cd /opt/zeex/backend
python3 -c "from passlib.hash import bcrypt; print(bcrypt.hash('YOUR_ADMIN_PASSWORD'))"
python3 -c "from passlib.hash import bcrypt; print(bcrypt.hash('YOUR_VIEWER_PASSWORD'))"
sudo nano users.json   # paste the new hashes
```

### 6) Run setup script

```bash
sudo bash /opt/zeex/deploy/setup.sh
```

This will:
- install apt deps (Python, ffmpeg, libgl1, nginx, Node 20),
- create the Python venv and install `requirements.txt`,
- `npm install && npm run build` the frontend,
- install + start the two systemd services,
- install the nginx site.

> Logs and snapshots go **straight to S3**. No `/var/zeex` is used on the EC2.

Edit nginx `server_name` to your EC2 hostname/IP (`/etc/nginx/sites-available/zeex`), then `sudo nginx -t && sudo systemctl reload nginx`.

For HTTPS, install `certbot` and run `sudo certbot --nginx -d yourdomain.com`.

### 7) Open the app

```
http://<EC2_PUBLIC_IP_OR_HOSTNAME>/
```

Log in as admin → see the camera list → toggle the ones you want to stream
(or wait for the scheduled start time). Switch to viewer to see only the
live view.

---

## Verifying it works

```bash
# Backend logs
journalctl -u zeex-backend -f

# Frontend logs
journalctl -u zeex-frontend -f

# Health check
curl -s http://127.0.0.1:8000/api/health | python3 -m json.tool

# S3 data (this is the ONLY place logs + snapshots live)
aws s3 ls s3://<bucket>/logs/$(date +%F)/
aws s3 ls s3://<bucket>/snapshots/$(date +%F)/

# Tail today's CSV directly from S3
aws s3 cp s3://<bucket>/logs/$(date +%F)/CAM-01.csv - | tail
```

---

## Adding / re-encoding workers

```bash
# On EC2, place new worker images under a folder of your choice
# (e.g. ~/zeex_dataset/<worker_id>/*.jpg) and a workers.csv
# (columns: worker_id,name,role,zone,shift).
cd ~/zeex_aws_cctv_deploy/backend
conda activate zeex
python encode_faces.py \
  --config config.yaml \
  --dataset ~/zeex_dataset \
  --workers-csv ~/zeex_workers.csv \
  --out encodings.pkl
sudo systemctl restart zeex-backend
```

`encodings.pkl` is reloaded only on backend restart (per your requirement — no live reload endpoint).

---

## Tuning per camera (admin UI)

The `/admin` page lets you change, per camera:

- Cosine threshold, YOLO conf, YOLO imgsz, detect-every-N-frames, min face px.
- Empty-zone frame count, low-people frame count, snapshot cadence (s).
- Person detection on/off and conf.
- `default_people` (= the low-occupancy threshold for that camera).
- Schedule `start` / `end` (HH:MM, local timezone from config).

Saving persists to `config.yaml` on disk and live-applies to a running worker.
Schedule changes take effect immediately via the in-memory scheduler.

---

## Important honest notes

1. **t3.xlarge is 4 vCPU, no GPU.** Concurrent capacity is capped to
   `limits.max_concurrent_cameras: 4` in config; running 8 cameras will not
   work on this instance. Start with 2 (per your plan); upgrade EC2 before
   scaling beyond that.

2. **Kinesis Video Streams is NOT used in this code.** As discussed, your
   RTSP is publicly reachable so KVS would only add cost. The codebase pulls
   RTSP directly. The `cameras/sources.py` module already abstracts this so
   you can add a `KVSSource` later without touching the worker.

3. **S3-only storage.** This build writes logs + snapshots **directly to S3**,
   nothing is persisted on the EC2. Set `globals.aws.enabled: true` and
   attach an IAM role with `s3:PutObject + s3:GetObject + s3:ListBucket` on
   the bucket. With `enabled: false` data is dropped (a loud warning logs
   on startup). On backend restart the CSVWriter seeds today's in-memory
   buffer from S3 so no rows are lost.

4. **CSV cadence is `globals.intervals.log_write_seconds` (default 30s)**,
   per camera. The full day's CSV is re-PUT to S3 on each interval. Rows
   live in memory between PUTs (~50 KB max per camera per day).

5. **Snapshot cadence is `globals.intervals.snapshot_seconds_day` (default 60s)**
   and `snapshot_seconds_night` (default 900s),
   per camera, only while `people_in_frame < default_people`.

6. **User password setup.** Copy `backend/users.example.json` to
   `backend/users.json`, then replace every placeholder hash before exposing
   the EC2 to the internet.

7. **JWT secret.** `globals.auth.jwt_secret` defaults to a placeholder.
   Replace it before deploy.
