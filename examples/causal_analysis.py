"""Run a deterministic example without a model provider or network call."""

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
print(result.stopped_reason)
