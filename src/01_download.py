"""Download NYC TLC Yellow Taxi monthly files and the zone lookup; write a manifest.

Usage: python3 src/01_download.py

- Files go to data/raw/. Existing files whose size matches the server's are kept.
- data/manifest.csv records URL, download time (UTC), bytes, SHA-256, Parquet row count
  and the schema of the two columns we use.
- 2025 (held-out test year): downloaded and checksummed only. The script reads
  the Parquet footer (row count, schema) but never reads trip rows.
"""
import csv
import datetime as dt
import hashlib
import os
import sys
import urllib.request

import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
BASE = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_{y}-{m:02d}.parquet"
ZONES_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"
YEARS = [2017, 2018, 2019, 2022, 2023, 2024, 2025]
MONTHS = [10, 11, 12]
USED_COLS = ["tpep_pickup_datetime", "PULocationID"]


def remote_size(url):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def download(url, path):
    size = remote_size(url)
    if os.path.exists(path) and os.path.getsize(path) == size:
        return size, False
    tmp = path + ".part"
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    if os.path.getsize(tmp) != size:
        raise RuntimeError(f"size mismatch for {url}")
    os.replace(tmp, path)
    return size, True


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main():
    os.makedirs(RAW, exist_ok=True)
    jobs = [(ZONES_URL, os.path.join(RAW, "taxi_zone_lookup.csv"))]
    for y in YEARS:
        for m in MONTHS:
            url = BASE.format(y=y, m=m)
            jobs.append((url, os.path.join(RAW, os.path.basename(url))))

    rows = []
    for url, path in jobs:
        size, fresh = download(url, path)
        rec = {
            "file": os.path.basename(path),
            "url": url,
            "downloaded_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
            if fresh else dt.datetime.fromtimestamp(os.path.getmtime(path), dt.timezone.utc).isoformat(timespec="seconds"),
            "bytes": size,
            "sha256": sha256(path),
            "num_rows": "",
            "pickup_type": "",
            "zone_type": "",
        }
        if path.endswith(".parquet"):
            pf = pq.ParquetFile(path)  # footer only
            schema = pf.schema_arrow
            rec["num_rows"] = pf.metadata.num_rows
            rec["pickup_type"] = str(schema.field(USED_COLS[0]).type)
            rec["zone_type"] = str(schema.field(USED_COLS[1]).type)
        rows.append(rec)
        print(f"{'downloaded' if fresh else 'kept      '} {rec['file']:40s} {size:>12,d} {rec['num_rows']}", flush=True)

    out = os.path.join(ROOT, "data", "manifest.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    total = sum(r["bytes"] for r in rows if r["file"].endswith(".parquet"))
    nrows = sum(r["num_rows"] for r in rows if r["file"].endswith(".parquet"))
    print(f"\n{len(rows) - 1} parquet files, {total:,d} bytes, {nrows:,d} raw rows -> {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
