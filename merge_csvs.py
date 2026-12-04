#!/usr/bin/env python3
"""Incrementally and idempotently merge CSV files from raw_data/ into combined_data.csv."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd

SUPPORTED_ENCODINGS = ("utf-8-sig", "utf-8", "latin-1")
SUPPORTED_DELIMITERS = (",", ";", "\t")
MANIFEST_FILENAME = ".merge_manifest.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


def compute_sha256(file_path: Path) -> str:
    """Compute the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def detect_encoding(file_path: Path) -> str:
    """Detect file encoding from utf-8-sig, utf-8, or latin-1."""
    raw = file_path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        try:
            raw.decode("utf-8-sig")
            return "utf-8-sig"
        except UnicodeDecodeError:
            return "latin-1"

    for encoding in ("utf-8", "latin-1"):
        try:
            raw.decode(encoding)
            return encoding
        except UnicodeDecodeError:
            continue
    return "latin-1"


def detect_delimiter(file_path: Path, encoding: str, sample_lines: int = 10) -> str:
    """Detect CSV delimiter from ',', ';', or '\\t' by inspecting sample lines."""
    lines: list[str] = []
    with file_path.open("r", encoding=encoding, errors="replace", newline="") as fh:
        for line in fh:
            if line.strip():
                lines.append(line)
            if len(lines) >= sample_lines:
                break

    if not lines:
        return ","

    best_delimiter = ","
    best_score = (-1.0, 0)

    for delimiter in SUPPORTED_DELIMITERS:
        rows = list(csv.reader(lines, delimiter=delimiter))
        header_cols = len(rows[0]) if rows else 0
        if header_cols <= 1:
            continue
        consistent = sum(1 for row in rows if len(row) == header_cols)
        score = (consistent / len(rows), header_cols)
        if score > best_score:
            best_score = score
            best_delimiter = delimiter

    if best_score[1] > 1:
        return best_delimiter

    try:
        dialect = csv.Sniffer().sniff("".join(lines), delimiters="".join(SUPPORTED_DELIMITERS))
        if dialect.delimiter in SUPPORTED_DELIMITERS:
            return dialect.delimiter
    except csv.Error:
        pass

    return ","


def read_csv_safely(file_path: Path) -> pd.DataFrame:
    """Read a CSV file with automatic encoding and delimiter detection."""
    encoding = detect_encoding(file_path)
    delimiter = detect_delimiter(file_path, encoding)
    return pd.read_csv(
        file_path,
        encoding=encoding,
        sep=delimiter,
        dtype=str,
        keep_default_na=False,
    )


def load_manifest(manifest_path: Path) -> dict[str, dict[str, object]]:
    """Load the merge manifest JSON file if it exists."""
    if not manifest_path.exists():
        return {"files": {}}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("files"), dict):
            return data
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Could not read manifest %s (%s); starting fresh.", manifest_path, exc)
    return {"files": {}}


def atomic_write_text(target_path: Path, content: str) -> None:
    """Atomically write text content to target_path via a temporary file."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
            encoding="utf-8",
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(content)
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def atomic_write_csv(df: pd.DataFrame, output_path: Path) -> None:
    """Write DataFrame to a temp CSV, verify it is non-empty and readable, then replace output_path."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
            encoding="utf-8",
            newline="",
        ) as tmp:
            tmp_path = Path(tmp.name)

        df.to_csv(tmp_path, index=False, encoding="utf-8")

        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise RuntimeError(f"Temporary output file {tmp_path} is empty.")

        verification = pd.read_csv(tmp_path, nrows=5, dtype=str, keep_default_na=False)
        if list(verification.columns) != list(df.columns):
            raise RuntimeError("Verification failed: written CSV columns do not match expected schema.")

        os.replace(tmp_path, output_path)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def align_schema(
    new_df: pd.DataFrame,
    master_columns: list[str],
    filename: str,
    allow_schema_drift: bool,
) -> pd.DataFrame | None:
    """Validate and align new_df columns against master_columns.

    Returns the aligned DataFrame, or None if the file should be skipped.
    """
    new_cols = list(new_df.columns)
    if new_cols == master_columns:
        return new_df

    master_set = set(master_columns)
    new_set = set(new_cols)

    if new_set == master_set and len(new_cols) == len(master_columns):
        logger.info("Reordering columns for %s to match master header.", filename)
        return new_df[master_columns]

    missing = [col for col in master_columns if col not in new_set]
    extra = [col for col in new_cols if col not in master_set]

    if not allow_schema_drift:
        logger.warning(
            "Skipping %s due to schema mismatch (missing=%s, extra=%s). "
            "Pass --allow-schema-drift to merge anyway.",
            filename,
            missing or "[]",
            extra or "[]",
        )
        return None

    logger.warning(
        "Schema drift allowed for %s (missing=%s filled with NaN, extra=%s).",
        filename,
        missing or "[]",
        extra or "[]",
    )
    aligned = new_df.copy()
    for col in missing:
        aligned[col] = float("nan")
    ordered_cols = master_columns + [col for col in new_cols if col not in master_set]
    return aligned[ordered_cols]


def count_csv_rows(csv_path: Path) -> int:
    """Count data rows in an existing CSV file."""
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return 0
    df = pd.read_csv(csv_path, usecols=[0], dtype=str, keep_default_na=False)
    return len(df)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Incrementally merge CSV files into a single master CSV."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("raw_data"),
        help="Directory containing source .csv files (default: raw_data)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("combined_data.csv"),
        help="Path to the master output CSV file (default: combined_data.csv)",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Clear the manifest and rebuild the output CSV from scratch.",
    )
    parser.add_argument(
        "--allow-schema-drift",
        action="store_true",
        help="Allow merging files with missing or extra columns (missing values filled with NaN).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    input_dir: Path = args.input_dir
    output_path: Path = args.output
    manifest_path = output_path.parent / MANIFEST_FILENAME

    if not input_dir.exists() or not input_dir.is_dir():
        logger.error("Input directory does not exist: %s", input_dir)
        return 1

    if args.rebuild:
        logger.info("--rebuild specified: clearing manifest and rebuilding %s.", output_path)
        manifest: dict[str, dict[str, object]] = {"files": {}}
        existing_output = False
    else:
        manifest = load_manifest(manifest_path)
        existing_output = output_path.exists() and output_path.stat().st_size > 0
        if manifest["files"] and not existing_output:
            logger.warning(
                "Manifest exists at %s but %s is missing; resetting manifest.",
                manifest_path,
                output_path,
            )
            manifest = {"files": {}}

    csv_files = sorted(
        (p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() == ".csv"),
        key=lambda p: p.name,
    )

    skipped_already_merged: list[str] = []
    skipped_schema_mismatch: list[str] = []
    pending_files: list[tuple[Path, str]] = []

    for csv_file in csv_files:
        file_hash = compute_sha256(csv_file)
        recorded = manifest["files"].get(csv_file.name)
        if isinstance(recorded, dict) and recorded.get("sha256") == file_hash:
            skipped_already_merged.append(csv_file.name)
        else:
            pending_files.append((csv_file, file_hash))

    merged_summary: list[tuple[str, int]] = []

    if pending_files:
        frames: list[pd.DataFrame] = []
        master_columns: list[str] | None = None

        if existing_output:
            master_df = pd.read_csv(output_path, dtype=str, keep_default_na=False)
            master_columns = list(master_df.columns)
            frames.append(master_df)

        for csv_file, file_hash in pending_files:
            try:
                df = read_csv_safely(csv_file)
            except Exception as exc:
                logger.warning("Skipping %s due to read error: %s", csv_file.name, exc)
                continue

            if master_columns is None:
                master_columns = list(df.columns)
                aligned_df = df
            else:
                aligned_df = align_schema(
                    df,
                    master_columns,
                    csv_file.name,
                    allow_schema_drift=args.allow_schema_drift,
                )
                if aligned_df is None:
                    skipped_schema_mismatch.append(csv_file.name)
                    continue
                if args.allow_schema_drift:
                    master_columns = list(aligned_df.columns)

            frames.append(aligned_df)
            row_count = len(aligned_df)
            merged_summary.append((csv_file.name, row_count))
            manifest["files"][csv_file.name] = {
                "sha256": file_hash,
                "rows": row_count,
            }

        if merged_summary:
            combined_df = pd.concat(frames, ignore_index=True)
            atomic_write_csv(combined_df, output_path)
            atomic_write_text(manifest_path, json.dumps(manifest, indent=2) + "\n")
            total_rows = len(combined_df)
        else:
            total_rows = count_csv_rows(output_path) if existing_output else 0
    else:
        total_rows = count_csv_rows(output_path) if existing_output else 0

    print("\n=== CSV Merge Summary ===")
    print(f"Input directory : {input_dir}")
    print(f"Output file     : {output_path}")
    print(f"Skipped (merged): {len(skipped_already_merged)}")
    if skipped_schema_mismatch:
        print(f"Skipped (schema): {len(skipped_schema_mismatch)} ({', '.join(skipped_schema_mismatch)})")
    print(f"Newly merged    : {len(merged_summary)}")
    for name, rows in merged_summary:
        print(f"  - {name}: {rows} rows")
    print(f"Total rows      : {total_rows}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
