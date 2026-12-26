# zamzontrolleybend

Zmazon tro||e! unified backend API built with **FastAPI**, **SQLAlchemy 2.0 (async)**, **Alembic**, **Neon PostgreSQL 16**, **Razorpay**, and **Meta DINOv2-Small (Apache-2.0, ONNX Runtime)**.

## Quick Start
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
alembic upgrade head
python -m app.db.bootstrap_store
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

For real DINOv2-Small ONNX vision inference, also install `requirements-vision.txt` (includes `onnxruntime` MIT & `opencv-python-headless` Apache-2.0) and place `dinov2_vits14.onnx` at `./models/dinov2_vits14.onnx`.
