"""Optional HTTP range transport for slow HF downloads; never converts weights."""

from __future__ import annotations

import hashlib
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from huggingface_hub import get_hf_file_metadata, hf_hub_url

from .common import ModelError, file_hash


def download_pinned_weight(repo, revision, filename, cache):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ModelError("下載模型需要固定完整 revision")
    url = hf_hub_url(repo, filename, revision=revision)
    metadata = get_hf_file_metadata(url)
    checksum, size = metadata.etag, metadata.size
    if not checksum or not re.fullmatch(r"[0-9a-f]{64}", checksum) or not size or size <= 0:
        raise ModelError("Range 下載需要官方 LFS SHA256 與檔案長度")
    destination = (
        Path(cache) / ("models--" + repo.replace("/", "--")) / "snapshots" / revision / filename
    )
    if destination.is_file() and file_hash(destination) == checksum:
        return destination
    parts = Path(cache) / "range_parts" / checksum
    parts.mkdir(parents=True, exist_ok=True)
    chunk_size = 2 * 1024 * 1024

    def fetch(start):
        end = min(start + chunk_size, size) - 1
        part = parts / f"{start:012d}.part"
        if part.is_file() and part.stat().st_size == end - start + 1:
            return
        temporary = part.with_suffix(".tmp")
        for attempt in range(5):
            try:
                with requests.get(
                    url + f"?download=true&range_chunk={start}",
                    headers={"Range": f"bytes={start}-{end}"},
                    stream=True,
                    timeout=(15, 45),
                ) as response:
                    if response.status_code != 206 or response.headers.get("Content-Range") != (
                        f"bytes {start}-{end}/{size}"
                    ):
                        raise ModelError(
                            f"官方伺服器未回傳要求的 HTTP Range：{response.status_code}"
                        )
                    with temporary.open("wb") as output:
                        for data in response.iter_content(65536):
                            output.write(data)
                if temporary.stat().st_size != end - start + 1:
                    raise ModelError("模型下載區塊長度不足")
                os.replace(temporary, part)
                return
            except (requests.RequestException, OSError, ModelError) as error:
                if attempt == 4:
                    raise ModelError(f"模型下載失敗；區塊已保留可續跑：{error}") from error
                time.sleep(1 + attempt)

    starts = range(0, size, chunk_size)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for number, _ in enumerate(pool.map(fetch, starts), 1):
            if number % 20 == 0:
                print(f"{repo}: verified range sizes {number}/{len(starts)}", flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".verified-download")
    sha = hashlib.sha256()
    with temporary.open("wb") as output:
        for start in starts:
            data = (parts / f"{start:012d}.part").read_bytes()
            sha.update(data)
            output.write(data)
        output.flush()
        os.fsync(output.fileno())
    if temporary.stat().st_size != size or sha.hexdigest() != checksum:
        raise ModelError("模型 SHA256 驗證失敗；不發布權重，請移走損壞的 range_parts 後重試")
    os.replace(temporary, destination)
    return destination
