"""Baixa e valida o arquivo bruto oficial do dataset UCI 235."""

from __future__ import annotations

import argparse
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/235/"
    "individual+household+electric+power+consumption.zip"
)
EXPECTED_FILENAME = "household_power_consumption.txt"
EXPECTED_HEADER = (
    "Date;Time;Global_active_power;Global_reactive_power;Voltage;"
    "Global_intensity;Sub_metering_1;Sub_metering_2;Sub_metering_3"
)
EXPECTED_DATA_ROWS = 2_075_259
MIN_RAW_FILE_BYTES = 100 * 1024 * 1024
DEFAULT_OUTPUT = Path("data/raw") / EXPECTED_FILENAME


class DatasetDownloadError(RuntimeError):
    """Erro de download, extração ou validação do dataset."""


def _validate_raw_file(
    path: Path,
    *,
    expected_rows: int | None = None,
    min_size: int | None = None,
) -> int:
    if expected_rows is None:
        expected_rows = EXPECTED_DATA_ROWS
    if min_size is None:
        min_size = MIN_RAW_FILE_BYTES
    if not path.is_file():
        raise DatasetDownloadError(f"Arquivo não encontrado: {path}")
    if path.stat().st_size < min_size:
        raise DatasetDownloadError(
            f"Arquivo menor que o esperado: {path.stat().st_size} bytes."
        )

    with path.open("rb") as stream:
        header = stream.readline().decode("utf-8-sig").strip()

    if header != EXPECTED_HEADER:
        raise DatasetDownloadError(
            "Cabeçalho inesperado no arquivo da UCI. "
            f"Encontrado: {header!r}"
        )

    with path.open("rb") as stream:
        total_lines = sum(1 for _ in stream)
    data_rows = total_lines - 1
    if data_rows != expected_rows:
        raise DatasetDownloadError(
            f"Quantidade de medições inesperada: {data_rows}; "
            f"esperado: {expected_rows}."
        )
    return data_rows


def download_dataset(
    output_path: str | Path = DEFAULT_OUTPUT,
    *,
    url: str = DATASET_URL,
    force: bool = False,
) -> Path:
    """Baixa o ZIP oficial, extrai somente o TXT e valida sua integridade."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and not force:
        _validate_raw_file(destination)
        print(f"Dataset já existe e foi validado: {destination}")
        return destination

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "tcc-deteccao-anomalias/1.0"},
    )

    with tempfile.TemporaryDirectory(prefix="uci-household-") as temp_dir:
        zip_path = Path(temp_dir) / "dataset.zip"
        extracted_path = Path(temp_dir) / EXPECTED_FILENAME

        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                with zip_path.open("wb") as archive_file:
                    shutil.copyfileobj(response, archive_file, length=1024 * 1024)
        except Exception as exc:
            raise DatasetDownloadError(
                f"Não foi possível baixar o arquivo oficial da UCI: {exc}"
            ) from exc

        if not zipfile.is_zipfile(zip_path):
            raise DatasetDownloadError("O download recebido não é um arquivo ZIP válido.")

        try:
            with zipfile.ZipFile(zip_path) as archive:
                corrupt_member = archive.testzip()
                if corrupt_member is not None:
                    raise DatasetDownloadError(
                        f"Arquivo corrompido dentro do ZIP: {corrupt_member}"
                    )
                matches = [
                    info
                    for info in archive.infolist()
                    if Path(info.filename).name == EXPECTED_FILENAME
                    and not info.is_dir()
                ]
                if len(matches) != 1:
                    raise DatasetDownloadError(
                        f"O ZIP deve conter exatamente um {EXPECTED_FILENAME}."
                    )

                member = matches[0]
                if member.file_size < MIN_RAW_FILE_BYTES:
                    raise DatasetDownloadError(
                        "O arquivo extraído é menor que o tamanho mínimo esperado."
                    )
                with archive.open(member) as source, extracted_path.open("wb") as target:
                    shutil.copyfileobj(source, target, length=1024 * 1024)
        except zipfile.BadZipFile as exc:
            raise DatasetDownloadError("O ZIP baixado está corrompido.") from exc

        _validate_raw_file(extracted_path)

        temporary_destination = destination.with_name(destination.name + ".part")
        try:
            shutil.copy2(extracted_path, temporary_destination)
            temporary_destination.replace(destination)
        finally:
            temporary_destination.unlink(missing_ok=True)

    rows = _validate_raw_file(destination)
    print(f"Dataset UCI validado: {rows:,} medições")
    print(f"Arquivo bruto: {destination}")
    print(f"Tamanho: {destination.stat().st_size:,} bytes")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Baixa e valida o dataset UCI Household Power Consumption."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Caminho de destino (padrão: {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Baixa novamente mesmo que já exista um arquivo válido.",
    )
    args = parser.parse_args()
    download_dataset(args.output, force=args.force)


if __name__ == "__main__":
    main()
