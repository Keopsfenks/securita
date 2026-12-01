"""scripts/fetch_demo.py: https-only redirects (followed by hand) and a size cap."""

import importlib.util
import sys
from pathlib import Path

import httpx
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "fetch_demo", Path(__file__).resolve().parents[1] / "scripts" / "fetch_demo.py"
)
assert _SPEC is not None and _SPEC.loader is not None
fetch_demo = importlib.util.module_from_spec(_SPEC)
sys.modules["fetch_demo"] = fetch_demo
_SPEC.loader.exec_module(fetch_demo)

SOURCE = {"name": "demo", "url": "https://a.example/v.mp4", "license": "CC0"}


def _client(routes: dict[str, httpx.Response]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        return routes[str(request.url)]

    return httpx.Client(transport=httpx.MockTransport(handler))


def _redirect(to: str) -> httpx.Response:
    return httpx.Response(302, headers={"Location": to})


def test_follows_https_redirects(tmp_path: Path) -> None:
    client = _client(
        {
            "https://a.example/v.mp4": _redirect("https://b.example/v.mp4"),
            "https://b.example/v.mp4": _redirect("/final.mp4"),
            "https://b.example/final.mp4": httpx.Response(200, content=b"video"),
        }
    )
    out = tmp_path / "demo.mp4"
    fetch_demo.fetch(SOURCE, out, client=client)
    assert out.read_bytes() == b"video"


def test_refuses_redirect_to_http(tmp_path: Path) -> None:
    client = _client(
        {
            "https://a.example/v.mp4": _redirect("http://b.example/v.mp4"),
            "http://b.example/v.mp4": httpx.Response(200, content=b"video"),
        }
    )
    out = tmp_path / "demo.mp4"
    with pytest.raises(ValueError, match="non-https"):
        fetch_demo.fetch(SOURCE, out, client=client)
    assert not out.exists()


def test_too_many_redirects(tmp_path: Path) -> None:
    routes = {f"https://a.example/{i}": _redirect(f"https://a.example/{i + 1}") for i in range(10)}
    routes["https://a.example/v.mp4"] = _redirect("https://a.example/0")
    with pytest.raises(ValueError, match="too many redirects"):
        fetch_demo.fetch(SOURCE, tmp_path / "demo.mp4", client=_client(routes))


def test_size_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fetch_demo, "MAX_BYTES", 10)
    out = tmp_path / "demo.mp4"
    client = _client({"https://a.example/v.mp4": httpx.Response(200, content=b"x" * 11)})
    with pytest.raises(ValueError, match="larger than"):
        fetch_demo.fetch(SOURCE, out, client=client)
    assert not out.exists() and not list(tmp_path.glob("*.part"))
    big = {"https://a.example/v.mp4": httpx.Response(200, headers={"Content-Length": "99"})}
    with pytest.raises(ValueError, match="larger than"):
        fetch_demo.fetch(SOURCE, out, client=_client(big))
    assert fetch_demo.MAX_BYTES == 10


def test_default_cap_is_500_mb() -> None:
    assert fetch_demo.MAX_BYTES == 500 * 1024 * 1024
