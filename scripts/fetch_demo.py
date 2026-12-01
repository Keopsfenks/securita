"""Download the demo video listed in config/demo_sources.yaml to data/demo.mp4.

Only https URLs from the YAML file are fetched; the license is printed and the optional
sha256 is verified. The repo ships no video and no URL.
"""

import argparse
import hashlib
import sys
from pathlib import Path
from urllib.parse import urlparse

import httpx
import yaml

DEFAULT_SOURCES = Path("config/demo_sources.yaml")
DEFAULT_OUT = Path("data/demo.mp4")


def load_sources(path: Path) -> list[dict[str, str]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    if not isinstance(raw, list):
        raise ValueError(f"{path} must contain a list of sources")
    sources: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict) or not all(k in item for k in ("name", "url", "license")):
            raise ValueError(f"{path}: each source needs name, url and license")
        sources.append({k: str(v) for k, v in item.items()})
    return sources


def fetch(source: dict[str, str], out: Path) -> None:
    url = source["url"]
    if urlparse(url).scheme != "https":
        raise ValueError(f"refusing non-https URL: {url}")
    print(f"Source:  {source['name']}")
    print(f"License: {source['license']}")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    digest = hashlib.sha256()
    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=60.0) as response:
            response.raise_for_status()
            if urlparse(str(response.url)).scheme != "https":
                raise ValueError(f"refusing redirect to non-https URL: {response.url}")
            with tmp.open("wb") as fh:
                for chunk in response.iter_bytes():
                    digest.update(chunk)
                    fh.write(chunk)
        expected = source.get("sha256")
        if expected and digest.hexdigest().lower() != expected.lower():
            raise ValueError(f"sha256 mismatch: expected {expected}, got {digest.hexdigest()}")
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"Saved {out}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=DEFAULT_SOURCES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--name", help="Source name to fetch (default: the first entry).")
    args = parser.parse_args(argv)
    try:
        sources = load_sources(args.sources)
        if not sources:
            print(
                f"No sources in {args.sources}. Add a video whose license you have checked.",
                file=sys.stderr,
            )
            return 1
        if args.name:
            matches = [s for s in sources if s["name"] == args.name]
            if not matches:
                print(f"No source named {args.name!r} in {args.sources}.", file=sys.stderr)
                return 1
            source = matches[0]
        else:
            source = sources[0]
        fetch(source, args.out)
    except (OSError, ValueError, httpx.HTTPError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
