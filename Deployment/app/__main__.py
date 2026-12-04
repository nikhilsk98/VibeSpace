"""``python -m app``: start the API with uvicorn on ``$PORT`` (default 8080)."""

from __future__ import annotations

import os

from vibespace_model.runtime import ensure_single_openmp


def main() -> None:
    """Run uvicorn (one worker; Cloud Run scales by instances)."""
    ensure_single_openmp()  # macOS only: LightGBM and PyTorch share one OpenMP runtime
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=os.environ.get("HOST", "0.0.0.0"),  # noqa: S104 - container port, Cloud Run fronts it
        port=int(os.environ.get("PORT", "8080")),
        workers=1,
        access_log=False,  # the app writes its own structured request log
        log_level=os.environ.get("UVICORN_LOG_LEVEL", "warning"),
    )


if __name__ == "__main__":
    main()
