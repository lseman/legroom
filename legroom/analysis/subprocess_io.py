"""Bounded subprocess transport shared by explicit benchmark commands."""

from __future__ import annotations

import math
import os
import signal
import subprocess
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from threading import Event, Thread
from typing import BinaryIO


def _valid_os_string(value: object) -> bool:
    if not isinstance(value, str) or "\0" in value:
        return False
    try:
        os.fsencode(value)
    except UnicodeError:
        return False
    return True


def validate_process_options(command: Sequence[str], timeout_seconds: float, *, label: str) -> tuple[str, ...]:
    """Freeze argv and reject unsupported resource controls before launch."""
    if isinstance(command, (str, bytes)) or not isinstance(command, Sequence):
        raise ValueError(f"{label} command must be an argument sequence")
    arguments = tuple(command)
    if not arguments or not all(_valid_os_string(part) for part in arguments) or not arguments[0]:
        raise ValueError(f"{label} command needs a nonempty executable and valid OS string arguments")
    try:
        valid_timeout = (not isinstance(timeout_seconds, bool) and isinstance(timeout_seconds, (int, float))
                         and math.isfinite(timeout_seconds) and timeout_seconds > 0)
    except OverflowError:
        valid_timeout = False
    if not valid_timeout:
        raise ValueError(f"{label} timeout must be finite and positive")
    return arguments


def process_environment(environment: Mapping[str, str] | None, *, label: str) -> dict[str, str] | None:
    """Copy an explicit environment without disclosing values in errors."""
    if environment is None:
        return None
    if not isinstance(environment, Mapping):
        raise ValueError(f"{label} environment must be a string mapping")
    copied = dict(environment)
    if any(not _valid_os_string(key) or not key or "=" in key
           or not _valid_os_string(value) for key, value in copied.items()):
        raise ValueError(f"{label} environment needs valid names and string values")
    return copied


def run_bounded_process(
    command: Sequence[str], payload: str, *, timeout_seconds: float, cwd: Path | None,
    environment: Mapping[str, str] | None, error_type: type[RuntimeError], label: str,
    max_capture_bytes: int = 1_000_000, max_detail_chars: int = 4000,
) -> subprocess.CompletedProcess[str]:
    """Capture bounded output and terminate the process group on completion."""
    capture_limit = "1 MB" if max_capture_bytes == 1_000_000 else f"{max_capture_bytes} bytes"
    encoded = payload.encode("utf-8")
    process = subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        cwd=cwd, env=environment, start_new_session=os.name == "posix",
    )
    assert process.stdin is not None and process.stdout is not None and process.stderr is not None
    stdin = process.stdin
    stdout = bytearray()
    stderr = bytearray()
    overflow = Event()
    errors: list[Exception] = []

    def stop() -> None:
        try:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL)
            elif process.poll() is None:
                process.kill()
        except ProcessLookupError:
            pass

    def read(stream: BinaryIO, target: bytearray, *, limited: bool) -> None:
        try:
            while chunk := stream.read(8192):
                if limited:
                    if len(target) + len(chunk) > max_capture_bytes:
                        overflow.set()
                        stop()
                        return
                    target.extend(chunk)
                else:
                    target.extend(chunk)
                    del target[:-max_detail_chars * 4]
        except OSError as exc:
            errors.append(exc)
        finally:
            stream.close()

    def write() -> None:
        try:
            stdin.write(encoded)
            stdin.flush()
        except OSError:
            # An early-exiting harness need not consume the request.
            pass
        finally:
            with suppress(OSError):
                stdin.close()

    workers = [
        Thread(target=read, args=(process.stdout, stdout), kwargs={"limited": True}, daemon=True),
        Thread(target=read, args=(process.stderr, stderr), kwargs={"limited": False}, daemon=True),
        Thread(target=write, daemon=True),
    ]
    for worker in workers:
        worker.start()
    try:
        process.wait(timeout=timeout_seconds)
    finally:
        # Also close inherited pipes held by descendants in this task's
        # POSIX process group, including after an early parent exit.
        stop()
        process.wait()
        for worker in workers:
            worker.join(timeout=1)
    if any(worker.is_alive() for worker in workers):
        raise error_type(f"{label} pipes did not close")
    if overflow.is_set():
        raise error_type(f"{label} output exceeded {capture_limit}")
    if errors:
        raise error_type(f"could not read {label} output: {type(errors[0]).__name__}")
    try:
        decoded = stdout.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise error_type(f"{label} stdout must be UTF-8") from exc
    return subprocess.CompletedProcess(
        command, process.returncode, decoded, stderr.decode("utf-8", errors="replace"),
    )
