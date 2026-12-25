import asyncio
import json
import threading
from typing import AsyncIterator, Callable, Iterable, Optional

_END = object()
HEARTBEAT = object()
# Tunnels drop a connection that stays silent, and reading a long prompt can take minutes.
HEARTBEAT_SECONDS = 15
HEARTBEAT_FRAME = ": keep-alive\n\n"


async def iterate_in_thread(
    make_iterable: Callable[[], Iterable], cancel: threading.Event, heartbeat: Optional[float] = None
) -> AsyncIterator:
    """Drive a blocking generator on its own thread.

    The generator owns the model lock, so it must always run to completion: when the
    client goes away this generator is cancelled, which sets `cancel` and lets the
    worker wind down by itself instead of being abandoned while holding the lock.

    With `heartbeat`, HEARTBEAT is yielded whenever that many seconds pass without an item.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def put(item) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, item)

    def worker() -> None:
        try:
            for item in make_iterable():
                put(item)
        except Exception as err:
            put(err)
        finally:
            put(_END)

    threading.Thread(target=worker, daemon=True).start()
    getter = None
    try:
        while True:
            getter = getter or asyncio.ensure_future(queue.get())
            done, _ = await asyncio.wait({getter}, timeout=heartbeat)
            if not done:
                yield HEARTBEAT
                continue
            item, getter = getter.result(), None
            if item is _END:
                return
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        if getter:
            getter.cancel()
        cancel.set()


def sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
