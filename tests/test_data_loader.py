"""Unit tests with small local fixtures. No network access."""
import hashlib
import io
import json
import urllib.request

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from src import config, data_loader as dl


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("unit tests must not use the network")
    monkeypatch.setattr(urllib.request, "urlopen", blocked)


# ---------------------------------------------------------------- paths
def test_paths_come_from_project_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the working directory must not matter
    assert (config.PROJECT_ROOT / "src" / "config.py").is_file()
    assert config.RAW_DIR == config.PROJECT_ROOT / "data" / "raw"
    assert config.PROCESSED_DIR == config.PROJECT_ROOT / "data" / "processed"


# ---------------------------------------------------------------- time series
def power_json(dates, value=1.5):
    return json.dumps({
        "header": {"time_standard": "LST"},
        "properties": {"parameter": {v: {d: value for d in dates} for v in config.TS_VARIABLES}},
        "parameters": {v: {"units": u} for v, u in config.TS_UNITS.items()},
    })


def validate(text, start="2015-01-01", end="2015-01-03"):
    frame, units, _ = dl.parse_power_json(text)
    return dl.validate_timeseries(frame, units, start, end)


def test_dates_are_parsed_and_sorted():
    clean, report = validate(power_json(["20150103", "20150101", "20150102"]))
    assert list(clean.index) == list(pd.date_range("2015-01-01", periods=3))
    assert report["records"] == 3
    assert report["duplicate_timestamps"] == 0


def test_sentinel_is_reported_and_not_filled():
    clean, report = validate(power_json(["20150101", "20150102", "20150103"], -999.0))
    assert report["sentinel_counts"]["T2M"] == 3
    assert report["missing_counts"]["T2M"] == 3
    assert clean["T2M"].isna().all()


def test_invalid_date_is_rejected():
    with pytest.raises(ValueError):
        dl.parse_power_json(power_json(["20150101", "20151345"]))


def test_missing_day_is_rejected():
    with pytest.raises(ValueError, match="1 missing days"):
        validate(power_json(["20150101", "20150103"]))


def test_duplicate_timestamp_is_rejected():
    frame, units, _ = dl.parse_power_json(power_json(["20150101", "20150102", "20150103"]))
    with pytest.raises(ValueError, match="duplicate"):
        dl.validate_timeseries(pd.concat([frame, frame.iloc[[0]]]), units,
                               "2015-01-01", "2015-01-03")
    with pytest.raises(ValueError, match="Duplicate keys"):
        dl.parse_power_json('{"a": {"20150101": 1, "20150101": 2}}')


def test_wrong_schema_is_rejected():
    frame, units, _ = dl.parse_power_json(power_json(["20150101"]))
    with pytest.raises(ValueError, match="Missing variables"):
        dl.validate_timeseries(frame.drop(columns="PS"), units, "2015-01-01", "2015-01-01")
    with pytest.raises(ValueError, match="Unexpected units"):
        dl.validate_timeseries(frame, {**units, "PS": "hPa"}, "2015-01-01", "2015-01-01")


# ---------------------------------------------------------------- images
def jpeg(size=(256, 256)):
    buffer = io.BytesIO()
    Image.new("RGB", size, (10, 120, 30)).save(buffer, format="JPEG")
    return buffer.getvalue()


@pytest.fixture
def parquet_file(tmp_path):
    rows = [  # (host, class, image bytes, leaf_id, leaf_grouped)
        ("Apple", "Apple___healthy", jpeg(), "a1", True),
        ("Tomato", "Tomato___healthy", jpeg(), "leaf_1", True),
        ("Tomato", "Tomato___healthy", jpeg(), None, False),
        ("Tomato", "Tomato___Leaf_Mold", b"not an image", "", False),
        ("Tomato", "Tomato___Leaf_Mold", jpeg((100, 80)), "leaf_2", True),
    ]
    table = pa.table({
        "image": [{"bytes": r[2], "path": None} for r in rows],
        "class_label": [r[1] for r in rows],
        "class_idx": pa.array(range(len(rows)), pa.int32()),
        "host": [r[0] for r in rows],
        "leaf_id": pa.array([r[3] for r in rows], pa.string()),
        "leaf_grouped": [r[4] for r in rows],
    })
    path = tmp_path / "part.parquet"
    pq.write_table(table, path)
    return path


def extract(tmp_path, parquet_file, per_class=None):
    selection = dl.choose_rows([parquet_file], per_class)
    return dl.extract_images([parquet_file], tmp_path / "images", selection,
                             root=tmp_path, batch_size=2)


def test_only_tomato_rows_are_selected(parquet_file):
    assert dl.choose_rows([parquet_file])["part.parquet"] == {1, 2, 3, 4}


def test_quick_sample_is_per_class_and_repeatable(parquet_file):
    first = dl.choose_rows([parquet_file], per_class=1)
    assert len(first["part.parquet"]) == 2
    assert first == dl.choose_rows([parquet_file], per_class=1)


def test_manifest_content_and_original_bytes(tmp_path, parquet_file):
    manifest = extract(tmp_path, parquet_file)
    assert list(manifest["source_row"]) == [1, 2, 3, 4]
    first = manifest.iloc[0]
    assert (first["width"], first["height"], first["mode"]) == (256, 256, "RGB")
    assert (tmp_path / first["path"]).read_bytes() == jpeg()
    assert list(manifest["valid"]) == [True, True, False, False]
    assert manifest.iloc[3]["error"] == "unexpected size"
    rows = list(dl.iter_images(manifest, root=tmp_path))
    assert len(rows) == 2 and rows[0][1].shape == (256, 256, 3)


def test_missing_leaf_id_is_kept_and_counted(tmp_path, parquet_file):
    path = tmp_path / "manifest.csv"
    extract(tmp_path, parquet_file).to_csv(path, index=False)
    manifest = dl.read_manifest(path)
    report = dl.summarize_images(manifest)
    assert report["empty_leaf_id"] == 2
    assert report["leaf_grouped_false"] == 2
    assert report["leaf_groups_reliable"] == 2
    assert report["valid_images"] == 2 and report["invalid_images"] == 2
    assert manifest.iloc[0]["leaf_id"] == "leaf_1"


# ---------------------------------------------------------------- cache
def test_valid_download_cache_is_reused(tmp_path):
    path = tmp_path / "file.bin"
    path.write_bytes(b"abc")
    sha = hashlib.sha256(b"abc").hexdigest()
    # urlopen is blocked, so this passes only if nothing is downloaded.
    assert dl.download_file("https://example.invalid/f", path, 3, sha) is False


def test_corrupt_cache_is_downloaded_again(tmp_path, monkeypatch):
    class Response(io.BytesIO):
        status = 200

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: Response(b"abc"))
    path = tmp_path / "file.bin"
    path.write_bytes(b"ab")  # incomplete file
    sha = hashlib.sha256(b"abc").hexdigest()
    assert dl.download_file("https://example.invalid/f", path, 3, sha) is True
    assert path.read_bytes() == b"abc"
    assert (tmp_path / "file.bin.corrupt").read_bytes() == b"ab"


def test_failed_download_is_reported(tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(urllib.request, "urlopen", offline)
    with pytest.raises(RuntimeError, match="Could not download"):
        dl.download_file("https://example.invalid/f", tmp_path / "x", attempts=1)


def test_extraction_cache_detects_missing_file(tmp_path, parquet_file):
    manifest = extract(tmp_path, parquet_file)
    manifest_path, meta_path = tmp_path / "m.csv", tmp_path / "m.json"
    manifest.to_csv(manifest_path, index=False)
    key = {"seed": 42}
    meta_path.write_text(json.dumps(
        {"key": key, "manifest_sha256": dl.sha256_file(manifest_path)}))
    assert dl.cache_is_valid(manifest_path, meta_path, key, tmp_path)
    assert not dl.cache_is_valid(manifest_path, meta_path, {"seed": 1}, tmp_path)
    (tmp_path / manifest.iloc[0]["path"]).unlink()
    assert not dl.cache_is_valid(manifest_path, meta_path, key, tmp_path)


def test_full_mode_requires_all_approved_classes():
    counts = {label: 600 for label in config.IMAGE_CLASSES}
    dl.check_image_requirements({"class_counts": counts, "valid_images": 6000}, "full")
    counts.pop("Tomato___healthy")
    with pytest.raises(ValueError, match="Tomato___healthy"):
        dl.check_image_requirements({"class_counts": counts, "valid_images": 5400}, "full")


def test_full_mode_requires_minimum_image_count():
    counts = {label: 1 for label in config.IMAGE_CLASSES}
    with pytest.raises(ValueError, match="valid images"):
        dl.check_image_requirements({"class_counts": counts, "valid_images": 10}, "full")
