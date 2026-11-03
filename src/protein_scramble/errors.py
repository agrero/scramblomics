"""Domain-specific exceptions with actionable context."""


class ProteinScrambleError(Exception):
    """Base class for expected application errors."""


class ValidationError(ProteinScrambleError, ValueError):
    """Raised when a domain record does not satisfy its schema."""

    def __init__(self, message: str, *, field: str | None = None) -> None:
        self.field = field
        prefix = f"{field}: " if field else ""
        super().__init__(prefix + message)


class ProcessingError(ProteinScrambleError, RuntimeError):
    """Raised when processing a specific record fails."""

    def __init__(self, message: str, *, record_id: str | None = None) -> None:
        self.record_id = record_id
        prefix = f"record_id={record_id}: " if record_id else ""
        super().__init__(prefix + message)
