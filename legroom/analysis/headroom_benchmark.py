"""Optional in-process baseline for the versioned agent trace suite."""

from importlib.metadata import version
from typing import Any

from .external_compressor import ExternalCompressorError


class HeadroomBaseline:
    def __init__(self) -> None:
        from headroom.compress import CompressConfig, compress

        self.compress = compress
        self.config = CompressConfig(protect_recent=2)
        self.benchmark_configuration = {
            "distribution": "headroom-ai",
            "version": version("headroom-ai"),
            "interface": "headroom.compress",
            "protect_recent": 2,
            "offline": True,
        }

    def __call__(self, messages: list[dict[str, Any]], model: str) -> list[dict[str, Any]]:
        output = self.compress(messages, model=model, config=self.config).messages
        if not isinstance(output, list) or any(not isinstance(msg, dict) for msg in output):
            raise ExternalCompressorError("Headroom returned invalid messages")
        return output
