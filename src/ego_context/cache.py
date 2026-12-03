"""Stream individual official videos into a bounded, lock-protected cache."""

import os
import shutil
import time
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from filelock import FileLock

from .config import digest


class CacheLimitError(OSError):
    """The configured cache capacity or required disk reserve was reached."""


class VideoCache:
    def __init__(self, settings):
        self.root = Path(settings["cache"]).resolve() / "managed-v1"
        self.root.mkdir(parents=True, exist_ok=True)
        if self.root.is_symlink() or self.root.resolve() != self.root:
            raise ValueError("Managed cache directory must be a physical directory")
        self.lock = FileLock(self._path(".lock"))
        self.capacity = int(settings["cache_max_gb"] * 1_000_000_000)
        self.reserve = int(settings["min_free_disk_gb"] * 1_000_000_000)
        self.attempts = settings["download_attempts"]

    def _path(self, name: str):
        path = self.root / name
        if path.parent != self.root or path.is_symlink() or path.resolve().parent != self.root:
            raise ValueError(f"Unsafe managed cache path {name!r}")
        if path.exists() and (not path.is_file() or path.stat().st_nlink != 1):
            raise ValueError(f"Expected a regular, single-link cache file at {path}")
        return path

    def _video(self, recording):
        key = digest(
            [
                recording["recording_id"],
                recording["camera"],
                recording["resolution"],
                recording["video_url"],
            ]
        )
        return self._path(f"{key}.mp4")

    def _limit(self):
        used = sum(
            self._path(p.name).stat().st_size
            for p in self.root.iterdir()
            if p.suffix in {".mp4", ".part"}
        )
        return min(self.capacity - used, shutil.disk_usage(self.root).free - self.reserve)

    def obtain(self, recording):
        """Caller holds the cache lock until evaluation and any release finish."""
        if recording["local_path"]:
            path = Path(recording["local_path"])
            if not path.is_file() or path.stat().st_size != recording["verified_bytes"]:
                raise OSError(f"Local video is missing or differs in byte size: {path}")
            return path
        video = self._video(recording)
        partial = self._path(video.stem + ".part")
        partial.unlink(missing_ok=True)
        limit = self._limit()
        if limit < 0:
            raise CacheLimitError("Cache limit or free disk reserve already exceeded")
        if video.is_file():
            return video
        url = recording["video_url"]
        if not url or urlsplit(url).scheme != "https":
            raise ValueError("Expected an HTTPS media URL from the official download index")
        for attempt in range(self.attempts):
            try:
                self._download(url, partial, limit)
                partial.replace(video)
                return video
            except CacheLimitError:
                raise
            except (OSError, ValueError, HTTPException) as error:
                if attempt + 1 == self.attempts or (
                    isinstance(error, HTTPError)
                    and 400 <= error.code < 500
                    and error.code not in {408, 429}
                ):
                    raise OSError(f"Video download failed ({type(error).__name__})") from error
                time.sleep(min(2**attempt, 8))
            finally:
                partial.unlink(missing_ok=True)

    def _download(self, url, partial, limit):
        request = Request(url, headers={"User-Agent": "ego-context-vlm/0.1"})
        received = 0
        with urlopen(request, timeout=30) as response:
            length = response.headers.get("Content-Length")
            expected = int(length) if length else None
            if response.status != 200 or response.headers.get_content_type() in {
                "text/html",
                "application/json",
                "text/plain",
            }:
                raise OSError("Media server returned an unexpected response")
            if expected is not None and expected > limit:
                raise CacheLimitError(f"Video requires {expected} bytes, only {limit} available")
            with partial.open("xb") as target:
                while chunk := response.read(1024 * 1024):
                    received += len(chunk)
                    if (
                        received > limit
                        or len(chunk) + self.reserve > shutil.disk_usage(self.root).free
                    ):
                        raise CacheLimitError("Video would exceed cache limit or free disk reserve")
                    target.write(chunk)
                if received == 0 or (expected is not None and received != expected):
                    raise OSError("Incomplete media download")
                target.flush()
                os.fsync(target.fileno())

    def release(self, recording, *, results_persisted: bool):
        if results_persisted and not recording["local_path"]:
            self._video(recording).unlink(missing_ok=True)
