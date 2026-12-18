"""Domain exceptions mapped cleanly to HTTP responses."""

from __future__ import annotations


class ScholarGPTError(Exception):
    """Base application exception."""

    status_code: int = 500
    error_code: str = "internal_error"

    def __init__(self, message: str, *, status_code: int | None = None, error_code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        if error_code is not None:
            self.error_code = error_code


class NotFoundError(ScholarGPTError):
    """Requested resource does not exist."""

    status_code = 404
    error_code = "not_found"


class DuplicateDocumentError(ScholarGPTError):
    """Uploaded document already exists in the target workspace."""

    status_code = 409
    error_code = "duplicate_document"

    def __init__(self, message: str, *, existing_paper_id: str) -> None:
        super().__init__(message)
        self.existing_paper_id = existing_paper_id


class InvalidDocumentError(ScholarGPTError):
    """Uploaded file failed validation or PDF parsing."""

    status_code = 400
    error_code = "invalid_document"


class DocumentTooLargeError(ScholarGPTError):
    """Uploaded PDF exceeds configured byte or page limits."""

    status_code = 413
    error_code = "document_too_large"


class EncryptedDocumentError(ScholarGPTError):
    """Uploaded PDF is password-protected or encrypted."""

    status_code = 422
    error_code = "encrypted_document"


class EmptyOrScannedDocumentError(ScholarGPTError):
    """Uploaded PDF contains no extractable text or appears to be image-only/scanned."""

    status_code = 422
    error_code = "empty_or_scanned_document"


class EmbeddingModelError(ScholarGPTError):
    """Embedding model initialization or inference failed."""

    status_code = 503
    error_code = "embedding_unavailable"


class IndexNotReadyError(ScholarGPTError):
    """Workspace retrieval index has no indexed documents yet."""

    status_code = 409
    error_code = "index_not_ready"
