"""Starting the app API (``/api``) when Cloud SQL is slow to answer.

The first load of every card's facts runs at startup. When it fails (a cold database can cancel it on the statement
timeout), the instance keeps serving ``/v2`` and v1 and ``/api`` answers 503 while the load is retried here in the
background, until it works. Before, one failed load left that instance without ``/api`` for its whole life.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from typing import Any

RETRY_DELAYS: tuple[float, ...] = (5.0, 10.0, 20.0, 40.0, 60.0)  # seconds before each retry; the last one repeats


async def keep_starting(
    api: Any, on_ready: Callable[[Any], None], log: Any, delays: Sequence[float] = RETRY_DELAYS
) -> int:
    """Retry ``api.start()`` until it works, then hand the service to ``on_ready``; returns the attempts used."""
    attempt = 0
    while True:
        await asyncio.sleep(delays[min(attempt, len(delays) - 1)])
        attempt += 1
        try:
            await api.start()
        except Exception as exc:  # noqa: BLE001 - logged and retried
            log.emit(
                "WARNING",
                "app api start retry failed",
                event="startup_api_retry",
                attempt=attempt,
                error=f"{type(exc).__name__}: {exc}"[:300],
            )
            continue
        on_ready(api)
        return attempt
