from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api import admin_ops, auth, catalog, commerce, trolleys
from app.core.config import get_settings
from app.core.database import init_db
from app.core.ws import ws_manager


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    settings.upload_path.mkdir(parents=True, exist_ok=True)
    if settings.effective_database_url.startswith("sqlite"):
        await init_db()
    if settings.auto_seed_demo:
        from app.db.seed import seed_database

        await seed_database()
    else:
        from app.db.bootstrap_store import bootstrap_store

        try:
            await bootstrap_store()
        except Exception as exc:
            print(f"[WARN] Bootstrap skipped/deferred: {exc}")
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Zmazon tro||e! API",
        version="1.0.0",
        description="Unified backend for Admin Web App, 10-inch Trolley App, Customer Mobile App & Jetson Edge",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    settings.upload_path.mkdir(parents=True, exist_ok=True)
    app.mount("/uploads", StaticFiles(directory=str(settings.upload_path)), name="uploads")

    app.include_router(auth.router)
    app.include_router(catalog.router)
    app.include_router(trolleys.router)
    app.include_router(commerce.router)
    app.include_router(admin_ops.router)

    @app.get("/api/health")
    async def health():
        return {
            "status": "ok",
            "app": settings.app_name,
            "env": settings.app_env,
            "vision_backend": settings.vision_backend,
            "razorpay_live_keys": settings.has_live_razorpay_keys,
        }

    @app.websocket("/ws/trolley/{trolley_key}")
    async def ws_trolley(websocket: WebSocket, trolley_key: str):
        room = f"trolley:{trolley_key.upper()}" if trolley_key.upper().startswith("TR-") else f"trolley:{trolley_key}"
        await ws_manager.connect(room, websocket)
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            await ws_manager.disconnect(room, websocket)

    @app.websocket("/ws/customer/{customer_id}")
    async def ws_customer(websocket: WebSocket, customer_id: str):
        room = f"customer:{customer_id}"
        await ws_manager.connect(room, websocket)
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            await ws_manager.disconnect(room, websocket)

    @app.websocket("/ws/admin")
    async def ws_admin(websocket: WebSocket):
        await ws_manager.connect("admin", websocket)
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            await ws_manager.disconnect("admin", websocket)

    return app


app = create_app()
