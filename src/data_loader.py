"""Download, cache and validate both datasets (no analytical preprocessing).

Command line (from the project root):
    python -m src.data_loader                 # both datasets, FULL mode
    python -m src.data_loader --mode quick    # small image sample for smoke tests

Notebook:
    from src.data_loader import load_timeseries, prepare_images, iter_images
"""
import argparse
import hashlib
import io
import json
import random
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

from src import config

USER_AGENT = "data-preprocessing-course-project"


# ---------------------------------------------------------------- helpers
def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_text_atomic(path, text):
    """Write to a temporary file first, so a crash never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(text, encoding="utf-8", newline="\n")
    temp.replace(path)


def download_file(url, path, size=None, sha256=None, attempts=3):
    """Download url to path. Reuse a valid cached file; resume a partial one.

    Returns True if something was downloaded, False if the cache was reused.
    """
    path = Path(path)

    def is_valid(file):
        if size is not None and file.stat().st_size != size:
            return False
        return sha256 is None or sha256_file(file) == sha256

    if path.exists():
        if is_valid(path):
            return False
        bad = path.with_name(path.name + ".corrupt")
        print(f"Cached file failed validation, kept as {bad.name}")
        path.replace(bad)

    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            done = part.stat().st_size if part.exists() else 0
            if size is None or done > size:
                done = 0  # cannot resume safely without a known size
            if size is None or done < size:
                headers = {"User-Agent": USER_AGENT}
                if done:
                    headers["Range"] = f"bytes={done}-"
                request = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(request, timeout=120) as response:
                    append = done and response.status == 206
                    with open(part, "ab" if append else "wb") as f:
                        for block in iter(lambda: response.read(1024 * 1024), b""):
                            f.write(block)
            if size is not None and part.stat().st_size < size:
                raise OSError(f"incomplete: {part.stat().st_size} of {size} bytes")
            if not is_valid(part):
                part.unlink()  # temporary file with wrong content
                raise OSError("size or SHA-256 does not match")
            part.replace(path)
            return True
        except OSError as error:  # includes URLError and timeouts
            last_error = error
            print(f"Download attempt {attempt}/{attempts} failed: {error}")
            if attempt < attempts:
                time.sleep(5 * attempt)
    raise RuntimeError(f"Could not download {url}: {last_error}")


# ---------------------------------------------------------------- Part A
def reject_duplicate_keys(pairs):
    """json.loads silently keeps the last duplicate key; fail instead."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate keys (timestamps) in the JSON response")
    return result


def parse_power_json(text):
    """Turn a NASA POWER JSON response into (raw DataFrame, units, header)."""
    payload = json.loads(text, object_pairs_hook=reject_duplicate_keys)
    try:
        series = payload["properties"]["parameter"]
        units = {name: info["units"] for name, info in payload["parameters"].items()}
        header = payload["header"]
    except KeyError as error:
        raise ValueError(f"Unexpected API response, missing {error}: "
                         f"{payload.get('messages')}") from error
    frame = pd.DataFrame(series)
    # format= makes any malformed timestamp raise an error.
    frame.index = pd.to_datetime(frame.index, format="%Y%m%d")
    frame.index.name = "date"
    return frame.sort_index(), units, header


def validate_timeseries(frame, units, start=config.TS_START, end=config.TS_END):
    """Check schema and calendar. Returns (clean frame, report).

    The only change to the values is: sentinel -999 becomes NaN. Nothing is
    filled, removed or scaled.
    """
    missing_columns = [c for c in config.TS_VARIABLES if c not in frame.columns]
    if missing_columns:
        raise ValueError(f"Missing variables: {missing_columns}")
    wrong_units = {c: units.get(c) for c in config.TS_VARIABLES
                   if units.get(c) != config.TS_UNITS[c]}
    if wrong_units:
        raise ValueError(f"Unexpected units: {wrong_units}")

    duplicates = int(frame.index.duplicated().sum())
    if duplicates:
        raise ValueError(f"{duplicates} duplicate timestamps")
    frame = frame[config.TS_VARIABLES].sort_index().apply(pd.to_numeric)
    expected = pd.date_range(start, end, freq="D")
    absent = expected.difference(frame.index)
    extra = frame.index.difference(expected)
    if len(absent) or len(extra):
        raise ValueError(f"Date range is not daily {start}..{end}: "
                         f"{len(absent)} missing days, {len(extra)} unexpected timestamps")

    sentinels = frame == config.TS_SENTINEL
    clean = frame.mask(sentinels).astype("float64")
    if np.isinf(clean.to_numpy()).any():
        raise ValueError("Infinite values found")
    target = clean[config.TS_TARGET]
    report = {
        "records": len(clean),
        "first_date": str(clean.index.min().date()),
        "last_date": str(clean.index.max().date()),
        "variables": {c: units[c] for c in config.TS_VARIABLES},
        "sentinel_counts": {c: int(sentinels[c].sum()) for c in clean.columns},
        "missing_counts": {c: int(clean[c].isna().sum()) for c in clean.columns},
        "duplicate_timestamps": duplicates,
        "target": config.TS_TARGET,
        "target_min": float(target.min()),
        "target_max": float(target.max()),
    }
    return clean, report


def load_timeseries(raw_dir=None):
    """Download (once) and validate the Delhi series. Returns (frame, report).

    The raw JSON is never modified. A side file stores its SHA-256 so that a
    damaged cache is detected and downloaded again.
    """
    raw_dir = Path(raw_dir or config.RAW_DIR / "timeseries")
    path = raw_dir / config.TS_RAW_FILE
    meta_path = path.with_suffix(".meta.json")
    meta = None
    if path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("url") != config.TS_URL or meta.get("sha256") != sha256_file(path):
            meta = None
    downloaded = meta is None
    if downloaded:
        if path.exists():
            path.replace(path.with_name(path.name + ".corrupt"))
        download_file(config.TS_URL, path)

    frame, units, header = parse_power_json(path.read_text(encoding="utf-8"))
    if header.get("time_standard") != config.TS_TIME_STANDARD:
        raise ValueError(f"Unexpected time standard: {header.get('time_standard')}")
    clean, report = validate_timeseries(frame, units)
    if report["records"] < config.TS_MIN_DAYS:
        raise ValueError("Less than two years of data")

    if downloaded:
        values = json.dumps(frame.to_dict(orient="list"), sort_keys=True)
        meta = {
            "url": config.TS_URL,
            "accessed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "api_version": header.get("api", {}).get("version"),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            # Hash of the numbers only: shows whether NASA revised the data.
            "values_sha256": hashlib.sha256(values.encode()).hexdigest(),
        }
        write_text_atomic(meta_path, json.dumps(meta, indent=2))
    report.update({"downloaded_now": downloaded, "source": meta})
    return clean, report


# ---------------------------------------------------------------- Part B
def choose_rows(parquet_paths, per_class=None, seed=config.SEED):
    """Pick the Tomato rows to keep, reading only the label columns.

    Returns {file name: set of row numbers}. per_class=None keeps every row.
    """
    found = {}
    for path in parquet_paths:
        table = pq.read_table(path, columns=["host", "class_label"]).to_pandas()
        tomato = table[table["host"] == config.IMAGE_HOST]
        unknown = set(tomato["class_label"]) - set(config.IMAGE_CLASSES)
        if unknown:
            raise ValueError(f"Unknown Tomato classes: {sorted(unknown)}")
        for row, label in tomato["class_label"].items():
            found.setdefault(label, []).append((Path(path).name, int(row)))

    rng = random.Random(seed)
    selection = {Path(path).name: set() for path in parquet_paths}
    for label in sorted(found):
        rows = found[label]
        if per_class is not None and len(rows) > per_class:
            rows = rng.sample(rows, per_class)
        for name, row in rows:
            selection[name].add(row)
    return selection


def inspect_image(data):
    """Fully decode the bytes. Returns width, height, mode, valid, error."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            width, height, mode = image.width, image.height, image.mode
            extension = {"JPEG": ".jpg", "PNG": ".png"}.get(image.format, ".img")
    except Exception as error:  # a broken file must be reported, not crash
        return {"width": 0, "height": 0, "mode": "", "valid": False,
                "error": type(error).__name__}, ".img"
    problems = []
    if (width, height) != config.IMAGE_SOURCE_SIZE:
        problems.append("unexpected size")
    if mode != "RGB":
        problems.append("not RGB")
    return {"width": width, "height": height, "mode": mode,
            "valid": not problems, "error": "; ".join(problems)}, extension


def extract_images(parquet_paths, image_dir, selection, root=config.PROJECT_ROOT,
                   batch_size=256):
    """Save the selected images unchanged (original bytes) and build a manifest.

    Only one batch is held in memory at a time.
    """
    records = []
    columns = ["image", "class_label", "class_idx", "leaf_id", "leaf_grouped"]
    for shard, path in enumerate(parquet_paths):
        name = Path(path).name
        wanted = selection.get(name, set())
        row = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size,
                                                       columns=columns):
            keep = [i for i in range(batch.num_rows) if row + i in wanted]
            if keep:
                for offset, item in zip(keep, batch.take(keep).to_pylist()):
                    label = item["class_label"]
                    if label not in config.IMAGE_CLASSES:  # also guards folder names
                        raise ValueError(f"Unexpected class: {label!r}")
                    data = item["image"]["bytes"]
                    info, extension = inspect_image(data)
                    image_id = f"s{shard}_r{row + offset:05d}"
                    target = Path(image_dir) / label.replace(" ", "_") / (image_id + extension)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
                    records.append({
                        "image_id": image_id,
                        "path": target.relative_to(root).as_posix(),
                        "class_label": label,
                        "class_idx": item["class_idx"],
                        **info,
                        "leaf_id": item["leaf_id"],
                        "leaf_grouped": item["leaf_grouped"],
                        "n_bytes": len(data),
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "source_file": name,
                        "source_row": row + offset,
                    })
            row += batch.num_rows
    return pd.DataFrame(records)


def read_manifest(path):
    return pd.read_csv(path, dtype={"leaf_id": "string", "error": "string"})


def cache_is_valid(manifest_path, meta_path, key, root=config.PROJECT_ROOT):
    """True if a complete earlier extraction with the same settings exists."""
    manifest_path, meta_path = Path(manifest_path), Path(meta_path)
    if not (manifest_path.exists() and meta_path.exists()):
        return False
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("key") != key or meta.get("manifest_sha256") != sha256_file(manifest_path):
        return False
    manifest = read_manifest(manifest_path)
    for relative, size in zip(manifest["path"], manifest["n_bytes"]):
        file = Path(root) / relative
        if not file.is_file() or file.stat().st_size != size:
            return False
    return True


def summarize_images(manifest):
    """Counts computed from the manifest (that is, from the loaded data)."""
    valid = manifest[manifest["valid"]]
    no_leaf_id = manifest["leaf_id"].isna() | (manifest["leaf_id"] == "")
    return {
        "images": len(manifest),
        "valid_images": len(valid),
        "invalid_images": len(manifest) - len(valid),
        "classes": int(valid["class_label"].nunique()),
        "class_counts": {k: int(v) for k, v in
                         valid["class_label"].value_counts().sort_index().items()},
        "dimensions": {f"{w}x{h} {m}": int(n) for (w, h, m), n in
                       manifest.groupby(["width", "height", "mode"]).size().items()},
        "empty_leaf_id": int(no_leaf_id.sum()),
        "leaf_grouped_false": int((~manifest["leaf_grouped"].astype(bool)).sum()),
        "leaf_groups_reliable": int(
            manifest.loc[manifest["leaf_grouped"].astype(bool), "leaf_id"].nunique()),
        "image_bytes": int(manifest["n_bytes"].sum()),
    }


def check_image_requirements(report, mode):
    """Fail if an approved class is missing or the full set is too small."""
    missing = sorted(set(config.IMAGE_CLASSES) - set(report["class_counts"]))
    if missing:
        raise ValueError(f"Classes without any valid image: {missing}")
    if mode == "full" and report["valid_images"] < config.IMAGE_MIN_COUNT:
        raise ValueError(f"Only {report['valid_images']} valid images")


def prepare_images(mode="full", raw_dir=None, processed_dir=None):
    """Download (once), extract Tomato images and validate them.

    Returns (manifest DataFrame, report). Nothing is resized or split.
    """
    per_class = config.MODES[mode]["images_per_class"]
    raw_dir = Path(raw_dir or config.RAW_DIR / "plantvillage")
    processed_dir = Path(processed_dir or config.PROCESSED_DIR)
    root = processed_dir.parents[1]  # <root>/data/processed

    downloaded = []
    parquet_paths = []
    for name, (size, sha256) in config.IMAGE_FILES.items():
        path = raw_dir / name
        print(f"Checking {name} ({size / 1e6:.0f} MB)")
        if download_file(config.IMAGE_BASE_URL + name, path, size, sha256):
            downloaded.append(name)
        parquet_paths.append(path)

    image_dir = processed_dir / f"tomato_{mode}"
    manifest_path = processed_dir / f"manifest_{mode}.csv"
    meta_path = processed_dir / f"manifest_{mode}.meta.json"
    key = {"revision": config.IMAGE_REVISION, "per_class": per_class, "seed": config.SEED}

    reused = cache_is_valid(manifest_path, meta_path, key, root)
    if not reused:
        meta_path.unlink(missing_ok=True)  # mark the extraction as unfinished
        selection = choose_rows(parquet_paths, per_class)
        manifest = extract_images(parquet_paths, image_dir, selection, root)
        write_text_atomic(manifest_path, manifest.to_csv(index=False, lineterminator="\n"))
        write_text_atomic(meta_path, json.dumps(
            {"key": key, "manifest_sha256": sha256_file(manifest_path)}, indent=2))
    manifest = read_manifest(manifest_path)

    report = summarize_images(manifest)
    report.update({
        "mode": mode,
        "official": mode == "full",
        "downloaded_now": downloaded,
        "reused_extraction": reused,
        "raw_bytes": sum(p.stat().st_size for p in parquet_paths),
        "manifest": manifest_path.relative_to(root).as_posix(),
    })
    check_image_requirements(report, mode)
    return manifest, report


def load_image(relative_path, root=config.PROJECT_ROOT):
    """One image as an RGB uint8 array."""
    with Image.open(Path(root) / relative_path) as image:
        return np.asarray(image.convert("RGB"))


def iter_images(manifest, root=config.PROJECT_ROOT):
    """Yield (manifest row, image array) one at a time, valid images only."""
    for row in manifest[manifest["valid"]].itertuples(index=False):
        yield row, load_image(row.path, root)


# ---------------------------------------------------------------- command line
def main():
    parser = argparse.ArgumentParser(description="Prepare the project datasets.")
    parser.add_argument("--mode", choices=list(config.MODES), default="full")
    parser.add_argument("--only", choices=["timeseries", "images"])
    args = parser.parse_args()

    if args.only != "images":
        _, report = load_timeseries()
        print("\n=== Part A: time series ===")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        write_text_atomic(config.PROCESSED_DIR / "report_timeseries.json",
                          json.dumps(report, indent=2))
    if args.only != "timeseries":
        _, report = prepare_images(args.mode)
        label = "official" if report["official"] else "SMOKE TEST ONLY, not a result"
        print(f"\n=== Part B: images, mode={args.mode} ({label}) ===")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        write_text_atomic(config.PROCESSED_DIR / f"report_images_{args.mode}.json",
                          json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
