"""Download Panopto lecture captions as text files.

Panopto's caption endpoint uses your browser login, not an API key. Set it up
once per login session:

1. Open any lecture on cvn.hosted.panopto.com in your browser while signed in.
2. In DevTools > Application > Cookies > https://cvn.hosted.panopto.com, copy
   the value of the `.ASPXAUTH` cookie.
3. Add this line to .env (it is gitignored):  PANOPTO_COOKIE = .ASPXAUTH=<pasted value>

Then run from the project root:  python -m utils.captions_crawler
"""

import argparse
import os
from pathlib import Path
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

HOST = "https://cvn.hosted.panopto.com"
# Without the language parameter Panopto returns an empty body even when logged in.
CAPTION_URL = HOST + "/Panopto/Pages/Transcription/GenerateSRT.ashx?id={video_id}&language=0"

VIDEOID_WITH_DATE = {
    "2026/09/11": "43810a32-b74d-4794-9761-b4c201789e63",
    "2026/09/18": "9f9a8467-c594-456d-ad6f-b4bf0116d5a5",
    "2026/09/25": "f5d762aa-de75-4365-af01-b4bf0116d5c5",
    "2026/10/02": "b0c6c780-f9fe-4655-b9d9-b4bf0116d5e3",
    "2026/10/09": "01356c0a-570e-4bd8-91bd-b4bf0116d607",
    "2026/10/16": "4819e66e-3f0b-4a58-8b64-b4bf0116d61f",
    "2026/10/23": "aa7636f8-f1e1-4ba6-b2f1-b4bf0116d64b",
    "2026/10/30": "814c1ab3-b5f9-43d0-b155-b4f30172daad",
    "2026/11/06": "bce51f34-a93e-46d5-a0d2-b4fb0003fecc",
    "2026/11/13": "4219ab5d-e4fc-45db-9505-b4bf0116d689",
    "2026/11/20": "a28b5dbc-2290-4ac8-8338-b4bf0116d69c",
}

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "src" / "rag" / "sources" / "captions"


def load_env(path=ROOT / ".env"):
    """Read KEY = value lines from .env without overriding real env vars."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        key = key.strip()
        if sep and key and not key.startswith("#"):
            os.environ.setdefault(key, value.strip().strip('"').strip("'"))


def fetch_captions(video_id, cookie, timeout=30):
    """Return caption text, or raise ValueError explaining what came back."""
    request = Request(
        CAPTION_URL.format(video_id=video_id),
        headers={"Cookie": cookie, "User-Agent": "Mozilla/5.0"},
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            body = response.read()
    except HTTPError as exc:
        raise ValueError(f"HTTP {exc.code}") from exc
    except URLError as exc:
        raise ValueError(f"network error: {exc.reason}") from exc

    # Panopto sends CRLF line endings; store plain LF so files are identical on every OS.
    text = body.decode("utf-8-sig", errors="replace").replace("\r\n", "\n").strip()
    # Panopto answers 200 with an empty body when the cookie is missing or
    # expired, and also when a session has no captions.
    if not text:
        raise ValueError("empty response (cookie expired, or no captions for this video)")
    if text.lstrip().startswith("<"):
        raise ValueError("got an HTML page instead of captions (probably a login page)")
    if "-->" not in text:
        raise ValueError("response does not look like SRT captions")
    return text


def main():
    parser = argparse.ArgumentParser(description="Download Panopto lecture captions as text files.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output folder")
    parser.add_argument("--delay", type=float, default=2.0, help="seconds between requests")
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args()

    load_env()
    cookie = os.environ.get("PANOPTO_COOKIE", "").strip()
    if not cookie:
        sys.exit(
            "PANOPTO_COOKIE is not set. See the instructions at the top of utils/captions_crawler.py."
        )

    args.out.mkdir(parents=True, exist_ok=True)
    saved, skipped, failed = 0, 0, []

    for i, (date, video_id) in enumerate(VIDEOID_WITH_DATE.items()):
        path = args.out / f"{date.replace('/', '-')}.txt"
        if path.exists() and not args.force:
            print(f"skip   {date}  (already downloaded)")
            skipped += 1
            continue
        if i:
            time.sleep(args.delay)
        try:
            text = fetch_captions(video_id, cookie)
        except ValueError as exc:
            print(f"FAIL   {date}  {exc}")
            failed.append(date)
            continue
        # newline="\n" stops Windows from turning each "\n" into "\r\n".
        path.write_text(text + "\n", encoding="utf-8", newline="\n")
        cues = text.count("-->")
        shown = path.relative_to(ROOT) if path.resolve().is_relative_to(ROOT) else path
        print(f"saved  {date}  {cues} caption lines -> {shown}")
        saved += 1

    print(f"\n{saved} saved, {skipped} skipped, {len(failed)} failed")
    if failed and not saved and not skipped:
        print(
            "Every request failed: the cookie is most likely expired. Copy a fresh one into .env."
        )
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
