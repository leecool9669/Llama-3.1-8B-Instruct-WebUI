import os
import re
import hashlib
import urllib.parse
from pathlib import Path

import requests

BASE_URL = "https://hf-mirror.com"

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg"}


def _safe_name(url: str) -> str:
    """Create a stable filename from URL."""
    parsed = urllib.parse.urlparse(url)
    base = Path(parsed.path).name or "asset"
    stem, ext = os.path.splitext(base)
    if not ext or ext.lower() not in IMG_EXTS:
        ext = ".bin"
    h = hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
    stem = re.sub(r"[^0-9A-Za-z._-]+", "_", stem)[:80] or "asset"
    return f"{stem}_{h}{ext.lower()}"


def extract_image_urls(html: str) -> list[str]:
    urls = set()
    # <img ... src="...">
    for m in re.finditer(r"<img[^>]+src=\"([^\"]+)\"", html, flags=re.IGNORECASE):
        urls.add(m.group(1))
    # og/twitter image
    for m in re.finditer(r"(?:og:image|twitter:image)\" content=\"([^\"]+)\"", html, flags=re.IGNORECASE):
        urls.add(m.group(1))

    normalized = []
    for u in urls:
        if not u:
            continue
        u = u.strip()
        if u.startswith("//"):
            u = "https:" + u
        elif u.startswith("/"):
            u = BASE_URL + u
        elif not (u.startswith("http://") or u.startswith("https://")):
            # skip unknown schemes (data:, etc.)
            continue

        path = urllib.parse.urlparse(u).path.lower()
        ext = os.path.splitext(path)[1]
        if ext in IMG_EXTS or "cdn-thumbnails" in u or "cdn-avatars" in u:
            normalized.append(u)

    # keep deterministic order
    return sorted(set(normalized))


def download(url: str, out_dir: Path, proxy: str | None = None) -> Path | None:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / _safe_name(url)
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path

    proxies = None
    if proxy:
        proxies = {"http": proxy, "https": proxy}

    r = requests.get(url, timeout=30, proxies=proxies)
    r.raise_for_status()
    out_path.write_bytes(r.content)
    return out_path


def main():
    template_dir = Path(__file__).resolve().parent
    html_path = template_dir / "upstream_hf" / "hf_mirror_page.html"
    out_dir = template_dir / "assets" / "hf"

    proxy = os.environ.get("HTTP_PROXY") or os.environ.get("HTTPS_PROXY")

    html = html_path.read_text(encoding="utf-8", errors="ignore")
    urls = extract_image_urls(html)

    # avoid downloading too many UI icon svgs; cap to a reasonable number
    max_items = int(os.environ.get("ASSET_MAX", "30"))
    urls = urls[:max_items]

    saved = []
    for u in urls:
        try:
            p = download(u, out_dir=out_dir, proxy=proxy)
            if p is not None:
                saved.append((u, str(p.relative_to(template_dir))))
        except Exception as e:
            print(f"[WARN] failed: {u} -> {e}")

    index_lines = ["# Downloaded UI assets", "", "This file is auto-generated.", ""]
    for u, rel in saved:
        index_lines.append(f"- {rel}")
    (out_dir / "_index.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")

    print(f"Downloaded {len(saved)}/{len(urls)} assets into {out_dir}")


if __name__ == "__main__":
    main()
