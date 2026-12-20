# Twelve Whys Engine

A small Python library for tracing a problem through up to twelve possible upstream causes. It asks an injected model one question at a time, rejects empty or repetitive answers, can request a repair, and can switch to fallback callers when a call fails. It returns the accepted chain even when a later call fails; it does not invent a replacement answer.

There is no model provider, network client, web server, or third-party dependency in this repository. You supply the callable that talks to your model service.

## Requirements

- Python 3.10 or newer
- No third-party packages

## Install and verify

From the repository directory:

```sh
python -m venv .venv
. .venv/bin/activate
python -m unittest -v
python -m compileall -q twelve_whys_engine.py test_twelve_whys_engine.py examples
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` instead. To run the tests without creating an environment, use the Python interpreter you already have:

```sh
python -m unittest -v
```

## Use

The callable receives a prompt string and must return an answer string. This deterministic example uses a local function, so it makes no network requests. Run the saved example with `python -m examples.causal_analysis`:

```python
from twelve_whys_engine import TwelveWhysEngine

causes = iter([
    "The application process ran out of available memory",
    "A scheduled report loaded an unbounded result set",
    "The report query had no pagination limit",
])

result = TwelveWhysEngine(lambda prompt: next(causes), max_depth=3).run(
    "The application stopped responding"
)

for step in result.steps:
    print(f"{step.level}. {step.question} -> {step.answer}")
print(result.stopped_reason)  # max_depth_reached
```

A production adapter can call your provider SDK and translate its response to text:

```python
from twelve_whys_engine import ModelCaller, TwelveWhysEngine


def ask_primary(prompt: str) -> str:
    # Call your provider here. Apply that SDK's request timeout and secret handling.
    return provider.generate(prompt).text


def ask_backup(prompt: str) -> str:
    return backup_provider.generate(prompt).text

engine = TwelveWhysEngine(
    ModelCaller("primary", ask_primary),
    fallback_models=[ModelCaller("backup", ask_backup)],
    max_depth=8,
    retries_per_caller=2,
)
result = engine.run("Customers cannot complete checkout")
```

The provider names above are examples: `provider` and `backup_provider` must be initialized by your application. Keep API keys in your deployment's secret store, not in source code or the problem text. Put network timeouts and provider-specific rate limits in the adapter; the engine cannot interrupt a callable that blocks indefinitely.

## Results and stop reasons

`TwelveWhysResult` contains:

- `original_problem`: trimmed input.
- `steps`: accepted `WhyStep` values (`level`, `question`, `answer`, `caller_name`, `attempts`, and `repaired`).
- `depth`: number of accepted causes.
- `stopped_reason`: `max_depth_reached`, `insufficient_evidence`, `all_callers_failed`, `all_callers_failed_during_repair`, or an `invalid_step...` reason.
- `degraded`: true if a fallback caller produced any response.
- `errors`: caller name, attempt number, and exception class only. Exception messages are intentionally omitted because they may contain credentials or prompt data.

A successful return does not prove that a cause is factually correct. The model's output still needs human review. Fallbacks run only after call errors or invalid non-string/oversized responses; a plausible but wrong answer cannot be detected mechanically.

## Configuration

- `max_depth`: integer from 1 to 12 (default 12).
- `retries_per_caller`: integer of at least 1 (default 2); applied independently to the primary and each fallback.
- `retry_delay_seconds`: finite, non-negative delay between failed retries (default 0). No delay is added after a caller's final retry.
- `repair_invalid_steps`: request one repaired answer for an empty, very short, or repetitive response (default true).
- `stop_on_insufficient_evidence`: when true (default), stop at the first explicit uncertainty marker. When false, ignore that response and use another bounded analysis level; uncertainty is never recorded as a cause.
- `similarity_threshold`: Jaccard token similarity in `(0, 1]` (default 0.82). Text normalization is Unicode-aware; zero is rejected because it would classify every pair as repetitive.
- `max_text_chars`: maximum characters in the trimmed problem or an individual model response (default 16,384; allowed range 1–1,000,000). Oversized model responses count as failed calls and can trigger retries/fallbacks.

## Security and integration boundary

The engine has no built-in credentials, persistence, telemetry, HTTP surface, or subprocess execution. Problem text and previous model answers are JSON-encoded in prompts and explicitly designated as untrusted evidence. This reduces accidental instruction mixing; it is not a security boundary for a model. Do not give model output privileged access to tools without independent authorization and validation. Adapter code is responsible for provider authentication, transport security, request timeouts, and its own data-retention rules.

The library is synchronous. Create separate instances for independent settings; each `run` keeps its analysis state local, but thread-safety of injected callables is the host application's responsibility.
