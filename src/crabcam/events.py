"""Fan out engine events to every connected browser (WebSocket /events).

The vision worker runs in a normal thread; the web server runs on an asyncio
event loop. ``publish`` may be called from any thread: it hands the message to
the loop with ``call_soon_threadsafe``, and each WebSocket client reads from its
own small queue. A slow client loses old messages instead of slowing the camera.
"""

from __future__ import annotations

import asyncio
import threading


class EventHub:
    def __init__(self, max_queue: int = 100):
        self._subscribers: set[asyncio.Queue] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock = threading.Lock()
        self.max_queue = max_queue

    def subscribe(self) -> asyncio.Queue:
        """Call from inside the event loop (the WebSocket handler)."""
        self._loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue(maxsize=self.max_queue)
        with self._lock:
            self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        with self._lock:
            self._subscribers.discard(q)

    def publish(self, message: dict) -> None:
        """Thread-safe: queue a message for every subscriber."""
        loop = self._loop
        if loop is None or loop.is_closed():
            return  # nobody has connected yet
        with self._lock:
            subscribers = list(self._subscribers)
        for q in subscribers:
            loop.call_soon_threadsafe(self._put, q, message)

    @staticmethod
    def _put(q: asyncio.Queue, message: dict) -> None:
        if q.full():
            try:
                q.get_nowait()  # drop the oldest
            except asyncio.QueueEmpty:
                pass
        q.put_nowait(message)
