"""Local web panel for reviewing alerts."""

from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Form, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.templating import Jinja2Templates

from securita.config import AppConfig
from securita.store import AlertRecord, AlertStore

PAGE_SIZE = 50
_TEMPLATES = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))
_FEEDBACK_LABELS = {"true_positive": "True positive", "false_positive": "False positive"}
_MEDIA_TYPES = {".mp4": "video/mp4", ".webm": "video/webm"}


def _local_time(value: datetime) -> str:
    return value.astimezone().strftime("%Y-%m-%d %H:%M:%S")


def _feedback_label(value: str | None) -> str:
    return _FEEDBACK_LABELS.get(value or "", "Unreviewed")


_TEMPLATES.env.filters["local_time"] = _local_time
_TEMPLATES.env.filters["feedback_label"] = _feedback_label


def _parse_page(raw: str | None) -> int:
    try:
        page = int(raw) if raw is not None else 1
    except ValueError:
        return 1
    return page if page >= 1 else 1


def create_app(config: AppConfig) -> FastAPI:
    app = FastAPI(title="Securita review panel", docs_url=None, redoc_url=None)
    db_path = Path(config.storage.db_path)
    clips_dir = Path(config.storage.clips_dir)

    def get_store() -> Iterator[AlertStore]:
        # One connection per request: sync endpoints run in a threadpool.
        store = AlertStore(db_path)
        try:
            yield store
        finally:
            store.close()

    def must_get(store: AlertStore, alert_id: int) -> AlertRecord:
        rec = store.get(alert_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="alert not found")
        return rec

    @app.get("/", response_class=HTMLResponse)
    def index(
        request: Request, store: Annotated[AlertStore, Depends(get_store)], page: str | None = None
    ) -> HTMLResponse:
        n = _parse_page(page)
        rows = store.list(limit=PAGE_SIZE + 1, offset=(n - 1) * PAGE_SIZE)
        return _TEMPLATES.TemplateResponse(
            request,
            "alerts.html",
            {
                "alerts": rows[:PAGE_SIZE],
                "page": n,
                "has_prev": n > 1,
                "has_next": len(rows) > PAGE_SIZE,
            },
        )

    @app.get("/alerts/{alert_id}", response_class=HTMLResponse)
    def detail(
        request: Request, alert_id: int, store: Annotated[AlertStore, Depends(get_store)]
    ) -> HTMLResponse:
        rec = must_get(store, alert_id)
        return _TEMPLATES.TemplateResponse(request, "alert_detail.html", {"alert": rec})

    @app.get("/clips/{alert_id}")
    def clip(
        alert_id: int,
        store: Annotated[AlertStore, Depends(get_store)],
        which: Literal["main", "upgrade"] = "main",
    ) -> FileResponse:
        rec = must_get(store, alert_id)
        stored = rec.upgrade_clip_path if which == "upgrade" else rec.clip_path
        if not stored:
            raise HTTPException(status_code=404, detail="no clip")
        root = clips_dir.resolve()
        path = Path(stored).resolve()
        media_type = _MEDIA_TYPES.get(path.suffix.lower())
        if media_type is None or not path.is_relative_to(root) or not path.is_file():
            raise HTTPException(status_code=404, detail="clip not found")
        return FileResponse(path, media_type=media_type)

    @app.post("/alerts/{alert_id}/feedback", response_class=HTMLResponse)
    def feedback(
        request: Request,
        alert_id: int,
        value: Annotated[Literal["true_positive", "false_positive"], Form()],
        store: Annotated[AlertStore, Depends(get_store)],
    ) -> HTMLResponse:
        must_get(store, alert_id)
        store.set_feedback(alert_id, value)
        return _TEMPLATES.TemplateResponse(
            request, "_feedback.html", {"alert": must_get(store, alert_id)}
        )

    return app
