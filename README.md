# Legroom

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lseman/legroom/main/assets/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/lseman/legroom/main/assets/logo-light.svg">
    <img src="https://raw.githubusercontent.com/lseman/legroom/main/assets/logo-light.svg" alt="Legroom" width="320">
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/legroom/"><img src="https://img.shields.io/pypi/v/legroom.svg" alt="PyPI version"></a>
  <a href="https://pypi.org/project/legroom/"><img src="https://img.shields.io/pypi/pyversions/legroom.svg" alt="Python versions"></a>
  <a href="https://pypi.org/project/legroom/"><img src="https://img.shields.io/pypi/dm/legroom.svg" alt="PyPI downloads"></a>
  <a href="https://github.com/lseman/legroom/blob/main/LICENSE"><img src="https://img.shields.io/github/license/lseman/legroom.svg" alt="License"></a>
</p>

Legroom compresses conversation history before you send it to an LLM. It can
pack repeated JSON fields, shorten logs, and replace duplicate file reads with
references. Use it from Python, the CLI, or a local proxy.

## Quick start

Install with Python 3.12 or newer.

```bash
pip install legroom
```

This example compresses an older log while keeping the last two messages intact.

```python
from legroom import CompressConfig, compress

log = "INFO health check passed\n" * 100 + "ERROR database timeout"
messages = [
    {"role": "user", "content": log},
    {"role": "assistant", "content": "I have the logs."},
    {"role": "user", "content": "What error did the logs show?"},
]

result = compress(messages, model="gpt-4o", config=CompressConfig(protect_recent=2))
print(result.tokens_before, result.tokens_after)  # 530 280
print(result.messages[0]["content"].splitlines()[-1])  # ERROR database timeout
```

Pass `result.messages` to your model. Text and log compression can omit details.
If you need to recover the original content, see [reversible compression](docs/python.md#reversible-compression-and-retention-limits).

## Command line

Save the conversation as a JSON array in `messages.json` and set a token budget.

```bash
legroom compress messages.json --budget 8000 -o compressed.json
```

Check `budget_met` in the output. Protected messages can push the conversation
over budget even when the command succeeds. The estimate excludes provider
tool and schema overhead.

## Claude Code and Codex

Launch an installed agent through a temporary local proxy.

```bash
legroom wrap claude
legroom wrap codex  # Uses Codex login, or OPENAI_API_KEY when set
```

The proxy stops when the agent exits. Legroom leaves agent configuration files unchanged.
It forwards credentials to the configured upstream, so use only trusted endpoints.
Run `legroom savings` to see estimated token savings across sessions.

## Guides

- [Python API](docs/python.md) covers token budgets, retention, and recovery.
- [CLI guide](docs/cli.md) covers cache audits, MCP, and the SDK worker.
- [Proxy setup](docs/proxy.md) covers client configuration, llama.cpp, and the dashboard.
- [Compression pipeline](docs/compression.md) explains how each format is handled and where information can be lost.
- [ML setup](docs/models.md) covers local inference and semantic deduplication.
- [Benchmarks](docs/evaluation.md) and [agent evaluation](docs/agent-optimization.md) explain how to measure savings and check task outcomes.
- [Migration notes](docs/cleanup.md) list breaking changes and replacements.

[MIT License](LICENSE)
