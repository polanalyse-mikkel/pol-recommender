import datetime
import logging
import sys
import traceback
from collections.abc import MutableMapping
from typing import Any

import orjson


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.datetime.now(datetime.UTC).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        reserved = {
            "name",
            "msg",
            "args",
            "levelname",
            "levelno",
            "pathname",
            "filename",
            "module",
            "exc_info",
            "exc_text",
            "stack_info",
            "lineno",
            "funcName",
            "created",
            "msecs",
            "relativeCreated",
            "thread",
            "threadName",
            "processName",
            "process",
            "message",
            "asctime",
            "taskName",
            "task",
        }

        for key, value in record.__dict__.items():
            if key not in reserved:
                payload[key] = value

        if record.exc_info:
            payload["traceback"] = "".join(traceback.format_exception(*record.exc_info))

        return orjson.dumps(payload).decode("utf-8")


class RunLoggerAdapter(logging.LoggerAdapter):
    def process(
        self, msg: Any, kwargs: MutableMapping[str, Any]
    ) -> tuple[Any, MutableMapping[str, Any]]:
        adapter_extra = dict(self.extra) if self.extra is not None else {}
        raw_extra = kwargs.get("extra")
        call_extra = dict(raw_extra) if raw_extra is not None else {}
        kwargs["extra"] = adapter_extra | call_extra
        return msg, kwargs


def get_logger(name: str = "recommender") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if logger.handlers:
        return logger

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)

    return logger


def get_run_logger(name: str, run_id: str) -> RunLoggerAdapter:
    logger = get_logger(name)
    return RunLoggerAdapter(logger, extra={"run_id": run_id})
