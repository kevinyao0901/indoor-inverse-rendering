"""Download only the HDF5 files required by the sample list.

Each Hypersim scene is a multi-gigabyte zip on Apple's CDN. Range requests
pull the listed frames without the rest of the archive. urllib is enough;
raw.githubusercontent.com is not required at runtime.
"""

from __future__ import annotations

import http.client
import ssl
import sys
import argparse
import time
import urllib.parse
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dip_data import FINAL_MODALITIES, GEOMETRY_MODALITIES, MANIFEST, RAW

ZIP_URL = "https://docs-assets.developer.apple.com/ml-research/datasets/hypersim/v1/scenes/{scene}.zip"
SSL_CONTEXT = ssl.create_default_context()
# One request per frame. zipfile will not read past the member.
zipfile.ZipExtFile.MIN_READ_SIZE = 8 * 1024 * 1024


def member_name(scene: str, camera: str, frame_id: int, modality: str) -> str:
    if modality in FINAL_MODALITIES:
        folder = f"scene_{camera}_final_hdf5"
    else:
        folder = f"scene_{camera}_geometry_hdf5"
    return f"{scene}/images/{folder}/frame.{int(frame_id):04d}.{modality}.hdf5"


class RangeFile:
    """File-like reader over one keep-alive connection. Enough for zipfile.ZipFile."""

    def __init__(self, url: str):
        parsed = urllib.parse.urlparse(url)
        self.host = parsed.netloc
        self.path = parsed.path or "/"
        self.offset = 0
        self.conn = None
        self._connect()
        self.size = self._content_length()

    def _connect(self) -> None:
        if self.conn is not None:
            self.conn.close()
        self.conn = http.client.HTTPSConnection(self.host, context=SSL_CONTEXT, timeout=180)

    def _content_length(self) -> int:
        self.conn.request("HEAD", self.path)
        response = self.conn.getresponse()
        length = response.headers.get("Content-Length")
        response.read()
        if not length:
            raise RuntimeError(f"no content-length for {self.path}")
        return int(length)

    def _read_range(self, start: int, end: int) -> bytes:
        expected = end - start + 1
        last_error = None
        for attempt in range(5):
            try:
                self.conn.request(
                    "GET",
                    self.path,
                    headers={"Range": f"bytes={start}-{end}", "Connection": "keep-alive"},
                )
                response = self.conn.getresponse()
                data = response.read(expected + 1)
                if response.status != 206:
                    raise RuntimeError(f"expected HTTP 206, got {response.status}")
                if len(data) != expected:
                    raise RuntimeError("unexpected range size")
                return data
            except Exception as error:  # reconnect and retry; the CDN drops idle sockets
                last_error = error
                time.sleep(1.0 * (attempt + 1))
                self._connect()
        raise RuntimeError(f"range {start}-{end} failed: {last_error}")

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=0):
        if whence == 0:
            self.offset = offset
        elif whence == 1:
            self.offset = min(self.offset + offset, self.size)
        elif whence == 2:
            self.offset = max(0, self.size + offset)
        return self.offset

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.offset
        n = min(n, self.size - self.offset)
        if n <= 0:
            return b""
        data = self._read_range(self.offset, self.offset + n - 1)
        self.offset += len(data)
        return data


def extract_scene(scene: str, members: list[str]) -> list[str]:
    pending = []
    for member in members:
        destination = RAW / member
        if destination.is_file() and destination.stat().st_size > 0:
            continue
        pending.append(member)
    if not pending:
        print(f"{scene}: all {len(members)} files already present", flush=True)
        return []

    url = ZIP_URL.format(scene=scene)
    print(f"{scene}: opening archive for {len(pending)} files", flush=True)
    remote = RangeFile(url)
    print(f"{scene}: zip is {remote.size / 1e9:.2f} GB", flush=True)
    missing = []
    try:
        archive = zipfile.ZipFile(remote)
    except Exception:
        remote.conn.close()
        raise
    with archive:
        available = set(archive.namelist())
        for member in pending:
            if member not in available:
                missing.append(member)
                print(f"  missing in zip: {member}", flush=True)
                continue
            print(f"  {member}", flush=True)
            archive.extract(member, RAW)
    remote.conn.close()
    return missing


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    manifest = pd.read_csv(args.manifest)
    missing = []
    for scene, group in manifest.groupby("scene_name", sort=False):
        members = []
        for row in group.itertuples(index=False):
            for modality in FINAL_MODALITIES + GEOMETRY_MODALITIES:
                members.append(
                    member_name(row.scene_name, row.camera_name, int(row.frame_id), modality)
                )
        missing.extend(extract_scene(str(scene), members))
    if missing:
        raise SystemExit(f"{len(missing)} files were not in the public zips")
    print("download complete", flush=True)


if __name__ == "__main__":
    main()
