"""Tests for the upload count and size safeguards."""

from io import BytesIO
import unittest
from types import SimpleNamespace

from app.components.upload_validation import (
    MAX_PDF_COUNT,
    MAX_PDF_SIZE_BYTES,
    MAX_TOTAL_UPLOAD_SIZE_BYTES,
    validate_uploaded_files,
)


def uploaded_file(name: str, size: int) -> SimpleNamespace:
    return SimpleNamespace(name=name, size=size)


class UploadValidationTests(unittest.TestCase):
    def test_accepts_uploads_within_each_limit(self) -> None:
        validation = validate_uploaded_files(
            [
                uploaded_file("first.pdf", 9 * 1024 * 1024),
                uploaded_file("second.pdf", 5 * 1024 * 1024),
            ]
        )

        self.assertTrue(validation.is_valid)
        self.assertEqual(validation.total_size_bytes, 14 * 1024 * 1024)

    def test_rejects_too_many_files(self) -> None:
        validation = validate_uploaded_files(
            [uploaded_file(f"{index}.pdf", 1) for index in range(MAX_PDF_COUNT + 1)]
        )

        self.assertFalse(validation.is_valid)
        self.assertTrue(any("no more than 3 PDFs" in error for error in validation.errors))

    def test_rejects_an_individual_file_over_10_mb(self) -> None:
        validation = validate_uploaded_files(
            [uploaded_file("large.pdf", MAX_PDF_SIZE_BYTES + 1)]
        )

        self.assertFalse(validation.is_valid)
        self.assertTrue(any("large.pdf" in error for error in validation.errors))

    def test_rejects_combined_size_over_15_mb(self) -> None:
        validation = validate_uploaded_files(
            [
                uploaded_file("one.pdf", 8 * 1024 * 1024),
                uploaded_file("two.pdf", 8 * 1024 * 1024),
            ]
        )

        self.assertFalse(validation.is_valid)
        self.assertTrue(
            any("combined limit is 15 MB" in error for error in validation.errors)
        )
        self.assertEqual(validation.total_size_bytes, 16 * 1024 * 1024)

    def test_accepts_exact_limits(self) -> None:
        validation = validate_uploaded_files(
            [
                uploaded_file("large.pdf", MAX_PDF_SIZE_BYTES),
                uploaded_file(
                    "small.pdf",
                    MAX_TOTAL_UPLOAD_SIZE_BYTES - MAX_PDF_SIZE_BYTES,
                ),
            ]
        )

        self.assertTrue(validation.is_valid)

    def test_measures_buffer_views_without_changing_file_position(self) -> None:
        uploaded = BytesIO(b"PDF bytes")
        uploaded.name = "buffer.pdf"
        uploaded.seek(3)

        validation = validate_uploaded_files([uploaded])

        self.assertTrue(validation.is_valid)
        self.assertEqual(validation.total_size_bytes, len(b"PDF bytes"))
        self.assertEqual(uploaded.tell(), 3)


if __name__ == "__main__":
    unittest.main()
