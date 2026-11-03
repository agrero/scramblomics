"""Logging helpers that preserve pipeline stage and record context."""

import logging


class ContextLoggerAdapter(logging.LoggerAdapter):
    """Logger adapter carrying stable pipeline context."""

    def process(self, msg, kwargs):
        extra = dict(self.extra)
        extra.update(kwargs.pop("extra", {}))
        kwargs["extra"] = extra
        return msg, kwargs


def get_logger(
    name: str, *, stage: str | None = None, record_id: str | None = None
) -> ContextLoggerAdapter:
    """Return a logger adapter with optional stage and record identity."""

    extra = {"stage": stage or name, "record_id": record_id or "-"}
    return ContextLoggerAdapter(logging.getLogger(name), extra)


def configure_logging(level: int = logging.INFO) -> None:
    """Configure a concise application-wide default logging format."""

    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s [%(name)s] stage=%(stage)s "
        "record_id=%(record_id)s %(message)s",
    )
