import asyncio
import json
from collections import defaultdict
from typing import Any, Dict, Set

from fastapi import WebSocket


class ConnectionManager:
    """Room-based WebSocket pub/sub hub for trolley, admin, and customer live updates."""

    def __init__(self) -> None:
        self._rooms: Dict[str, Set[WebSocket]] = defaultdict(set)
        self._lock = asyncio.Lock()

    async def connect(self, room: str, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._rooms[room].add(websocket)

    async def disconnect(self, room: str, websocket: WebSocket) -> None:
        async with self._lock:
            conns = self._rooms.get(room)
            if conns:
                conns.discard(websocket)
                if not conns:
                    self._rooms.pop(room, None)

    async def broadcast(self, room: str, event: str, data: Dict[str, Any]) -> None:
        payload = json.dumps({"event": event, "data": data}, default=str)
        async with self._lock:
            targets = list(self._rooms.get(room, ()))
        dead: list[WebSocket] = []
        for ws in targets:
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        if dead:
            async with self._lock:
                conns = self._rooms.get(room)
                if conns:
                    for ws in dead:
                        conns.discard(ws)

    async def notify_trolley(self, trolley_id: str, trolley_code: str, event: str, data: Dict[str, Any]) -> None:
        await asyncio.gather(
            self.broadcast(f"trolley:{trolley_id}", event, data),
            self.broadcast(f"trolley:{trolley_code}", event, data),
            self.broadcast("admin", event, {"trolley_id": trolley_id, "trolley_code": trolley_code, **data}),
        )

    async def notify_customer(self, customer_id: str, event: str, data: Dict[str, Any]) -> None:
        await self.broadcast(f"customer:{customer_id}", event, data)

    async def notify_admin(self, event: str, data: Dict[str, Any]) -> None:
        await self.broadcast("admin", event, data)


ws_manager = ConnectionManager()
