"""Download one file with retries, an MD5 check and an atomic rename."""
import hashlib
import time
from pathlib import Path

import requests


def fetch(url, dst, md5=None, tries=6, wait=5, timeout=120):
    """Save url to dst. Dropped connections, bad checksums and 5xx/429 replies are retried."""
    dst = Path(dst)
    if dst.exists():
        return dst
    tmp = dst.with_name(dst.name + ".part")
    for attempt in range(1, tries + 1):
        try:
            h = hashlib.md5()
            with requests.get(url, stream=True, timeout=timeout) as r, open(tmp, "wb") as f:
                if r.status_code != 429 and 400 <= r.status_code < 500:
                    raise SystemExit(f"{r.status_code} for {url}")
                r.raise_for_status()
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk); h.update(chunk)
            if md5 and h.hexdigest() != md5:
                raise OSError("checksum mismatch")
            tmp.rename(dst)
            return dst
        except (requests.RequestException, OSError) as e:
            tmp.unlink(missing_ok=True)
            if attempt == tries:
                raise
            print(f"  attempt {attempt} failed ({type(e).__name__}); retrying")
            time.sleep(wait * 2 ** (attempt - 1))
