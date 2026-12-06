from __future__ import annotations

import io
import zipfile

import pytest

import scripts.download_uci_dataset as downloader


def _zip_payload(filename: str, content: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(filename, content)
    return buffer.getvalue()


def _raw_content(rows: int = 2) -> bytes:
    header = (downloader.EXPECTED_HEADER + "\n").encode()
    records = b"".join(
        f"16/12/2006;00:0{i}:00;1.0;0.1;240;4;0;0;0\n".encode()
        for i in range(rows)
    )
    return header + records


def test_download_extracts_and_validates_official_file(tmp_path, monkeypatch):
    payload = _zip_payload(
        downloader.EXPECTED_FILENAME,
        _raw_content(rows=2),
    )
    monkeypatch.setattr(downloader, "EXPECTED_DATA_ROWS", 2)
    monkeypatch.setattr(downloader, "MIN_RAW_FILE_BYTES", 1)

    def fake_urlopen(request, timeout):
        assert request.full_url == downloader.DATASET_URL
        assert timeout == 180
        return io.BytesIO(payload)

    monkeypatch.setattr(downloader.urllib.request, "urlopen", fake_urlopen)

    destination = tmp_path / "data" / "raw" / downloader.EXPECTED_FILENAME
    result = downloader.download_dataset(destination)

    assert result == destination
    assert destination.read_bytes() == _raw_content(rows=2)


def test_existing_valid_file_is_reused_without_network(tmp_path, monkeypatch):
    monkeypatch.setattr(downloader, "EXPECTED_DATA_ROWS", 2)
    monkeypatch.setattr(downloader, "MIN_RAW_FILE_BYTES", 1)
    destination = tmp_path / downloader.EXPECTED_FILENAME
    destination.write_bytes(_raw_content(rows=2))

    def unexpected_download(*args, **kwargs):
        raise AssertionError("O download não deveria ser chamado.")

    monkeypatch.setattr(downloader.urllib.request, "urlopen", unexpected_download)
    assert downloader.download_dataset(destination) == destination


def test_invalid_row_count_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(downloader, "EXPECTED_DATA_ROWS", 3)
    monkeypatch.setattr(downloader, "MIN_RAW_FILE_BYTES", 1)
    path = tmp_path / downloader.EXPECTED_FILENAME
    path.write_bytes(_raw_content(rows=2))

    with pytest.raises(downloader.DatasetDownloadError, match="Quantidade"):
        downloader._validate_raw_file(path)


def test_invalid_header_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(downloader, "EXPECTED_DATA_ROWS", 1)
    monkeypatch.setattr(downloader, "MIN_RAW_FILE_BYTES", 1)
    path = tmp_path / downloader.EXPECTED_FILENAME
    path.write_text("Date;Time;WrongColumn\nrow\n", encoding="utf-8")

    with pytest.raises(downloader.DatasetDownloadError, match="Cabeçalho"):
        downloader._validate_raw_file(path)


def test_zip_without_expected_file_is_rejected(tmp_path, monkeypatch):
    payload = _zip_payload("other.txt", b"not the dataset")
    monkeypatch.setattr(downloader, "MIN_RAW_FILE_BYTES", 1)

    def fake_urlopen(request, timeout):
        return io.BytesIO(payload)

    monkeypatch.setattr(downloader.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(downloader.DatasetDownloadError, match="deve conter"):
        downloader.download_dataset(tmp_path / downloader.EXPECTED_FILENAME)
