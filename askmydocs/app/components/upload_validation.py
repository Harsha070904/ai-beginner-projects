"""Validate uploaded PDF counts and sizes before document processing."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


MAX_PDF_COUNT = 3
MAX_PDF_SIZE_BYTES = 10 * 1024 * 1024
MAX_TOTAL_UPLOAD_SIZE_BYTES = 15 * 1024 * 1024


@dataclass(frozen=True)
class UploadValidation:
    """The measured upload size and any reasons the selection is invalid."""

    total_size_bytes: int
    errors: tuple[str, ...]

    @property
    def is_valid(self) -> bool:
        """Return whether the complete selection satisfies all configured limits."""
        return not self.errors


def _file_size_bytes(uploaded_file: Any) -> int:
    size = getattr(uploaded_file, "size", None)
    if isinstance(size, int) and not isinstance(size, bool) and size >= 0:
        return size

    get_buffer = getattr(uploaded_file, "getbuffer", None)
    if callable(get_buffer):
        return get_buffer().nbytes

    tell = getattr(uploaded_file, "tell", None)
    seek = getattr(uploaded_file, "seek", None)
    read = getattr(uploaded_file, "read", None)
    if not callable(tell) or not callable(seek) or not callable(read):
        raise ValueError("An uploaded file's size could not be determined.")

    original_position = tell()
    total_size = 0
    try:
        seek(0)
        while True:
            block = read(1024 * 1024)
            if not block:
                break
            total_size += len(block)
    finally:
        seek(original_position)
    return total_size


def validate_uploaded_files(
    uploaded_files: Sequence[Any],
    max_file_count: int = MAX_PDF_COUNT,
    max_file_size_bytes: int = MAX_PDF_SIZE_BYTES,
    max_total_size_bytes: int = MAX_TOTAL_UPLOAD_SIZE_BYTES,
) -> UploadValidation:
    """Validate all selected files without loading their contents into copies."""
    for setting_name, setting in (
        ("max_file_count", max_file_count),
        ("max_file_size_bytes", max_file_size_bytes),
        ("max_total_size_bytes", max_total_size_bytes),
    ):
        if isinstance(setting, bool) or not isinstance(setting, int):
            raise TypeError(f"{setting_name} must be an integer.")
        if setting <= 0:
            raise ValueError(f"{setting_name} must be greater than zero.")

    errors: list[str] = []
    if len(uploaded_files) > max_file_count:
        errors.append(
            f"Select no more than {max_file_count} PDFs "
            f"(you selected {len(uploaded_files)})."
        )

    total_size = 0
    for uploaded_file in uploaded_files:
        file_size = _file_size_bytes(uploaded_file)
        total_size += file_size
        if file_size > max_file_size_bytes:
            file_name = getattr(uploaded_file, "name", "A PDF")
            errors.append(
                f"'{file_name}' is {file_size / (1024 * 1024):.1f} MB. "
                f"Each PDF must be no larger than "
                f"{max_file_size_bytes / (1024 * 1024):g} MB."
            )

    if total_size > max_total_size_bytes:
        errors.append(
            f"The selected PDFs total {total_size / (1024 * 1024):.1f} MB. "
            f"The combined limit is "
            f"{max_total_size_bytes / (1024 * 1024):g} MB."
        )

    return UploadValidation(total_size_bytes=total_size, errors=tuple(errors))
