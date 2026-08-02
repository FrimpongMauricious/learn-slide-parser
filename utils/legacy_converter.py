"""Converts legacy Microsoft Office files (.ppt, .doc) to their modern OOXML
equivalents (.pptx, .docx) via headless LibreOffice, so the existing pptx/docx
parsers can be reused as-is.
"""
import os
import subprocess

# Command used to invoke LibreOffice. If "soffice" isn't on PATH, point this
# at the full executable path instead (same idea as pytesseract.tesseract_cmd
# in parsers/image_parser.py), e.g.:
#   utils.legacy_converter.SOFFICE_CMD = r"C:\Program Files\LibreOffice\program\soffice.exe"
SOFFICE_CMD = "soffice"

CONVERSION_TIMEOUT_SECONDS = 120


def convert_legacy_office(file_path: str, target_format: str) -> str:
    """Convert a legacy Office file (.ppt/.doc) to a modern format using
    headless LibreOffice.

    Args:
        file_path: path to the legacy source file.
        target_format: target format, without a dot (e.g. "pptx" or "docx").

    Returns:
        Path to the converted file, written into the same directory as the
        source file.

    Raises:
        RuntimeError: if LibreOffice isn't installed/found on the system, the
            conversion process fails, or it doesn't produce the expected
            output file.
    """
    outdir = os.path.dirname(file_path)

    try:
        result = subprocess.run(
            [
                SOFFICE_CMD,
                "--headless",
                "--convert-to", target_format,
                "--outdir", outdir,
                file_path,
            ],
            capture_output=True,
            text=True,
            timeout=CONVERSION_TIMEOUT_SECONDS,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"LibreOffice ('{SOFFICE_CMD}') was not found on the system. It must be "
            "installed separately (it's not a Python package) and either be on PATH "
            "or referenced via utils.legacy_converter.SOFFICE_CMD. See README.md."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"LibreOffice conversion of '{file_path}' timed out after "
            f"{CONVERSION_TIMEOUT_SECONDS}s."
        ) from exc

    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or "no output"
        raise RuntimeError(
            f"LibreOffice failed to convert '{file_path}' to {target_format}: {detail}"
        )

    base_name = os.path.splitext(os.path.basename(file_path))[0]
    converted_path = os.path.join(outdir, f"{base_name}.{target_format}")

    if not os.path.exists(converted_path):
        raise RuntimeError(
            f"LibreOffice reported success but the expected output file "
            f"'{converted_path}' was not found."
        )

    return converted_path
