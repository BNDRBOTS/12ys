
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, List, Optional, Sequence
import re
import time


class TwelveWhysError(Exception):
    pass


class AllCallersFailed(TwelveWhysError):
    pass


@dataclass
class WhyStep:
    level: int
    question: str
    answer: str
    caller_name: str
    attempts: int
    repaired: bool = False


@dataclass
class TwelveWhysResult:
    original_problem: str
    steps: List[WhyStep] = field(default_factory=list)
    stopped_reason: str = ""
    degraded: bool = False
    errors: List[str] = field(default_factory=list)

    @property
    def depth(self) -> int:
        return len(self.steps)


class ModelCaller:
    """Small adapter around a callable: callable(prompt: str) -> str."""
    def __init__(self, name: str, fn: Callable[[str], str]):
        self.name = name
        self.fn = fn

    def __call__(self, prompt: str) -> str:
        return self.fn(prompt)


class TwelveWhysEngine:
    def __init__(
        self,
        primary_model: ModelCaller | Callable[[str], str],
        fallback_models: Optional[Sequence[ModelCaller | Callable[[str], str]]] = None,
        *,
        max_depth: int = 12,
        retries_per_caller: int = 2,
        retry_delay_seconds: float = 0.0,
        repair_invalid_steps: bool = True,
        stop_on_insufficient_evidence: bool = True,
        similarity_threshold: float = 0.82,
    ):
        if max_depth < 1 or max_depth > 12:
            raise ValueError("max_depth must be between 1 and 12")
        if retries_per_caller < 1:
            raise ValueError("retries_per_caller must be >= 1")

        self.max_depth = max_depth
        self.retries_per_caller = retries_per_caller
        self.retry_delay_seconds = retry_delay_seconds
        self.repair_invalid_steps = repair_invalid_steps
        self.stop_on_insufficient_evidence = stop_on_insufficient_evidence
        self.similarity_threshold = similarity_threshold

        self.callers = [self._normalize_caller("primary", primary_model)]
        for i, c in enumerate(fallback_models or [], start=1):
            self.callers.append(self._normalize_caller(f"fallback_{i}", c))

    @staticmethod
    def _normalize_caller(default_name, caller):
        if isinstance(caller, ModelCaller):
            return caller
        if not callable(caller):
            raise TypeError("model caller must be callable")
        return ModelCaller(default_name, caller)

    @staticmethod
    def _normalize_text(text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[^a-z0-9\s]", "", text)
        return text

    @classmethod
    def _tokens(cls, text: str) -> set[str]:
        return set(cls._normalize_text(text).split())

    @classmethod
    def _similarity(cls, a: str, b: str) -> float:
        ta, tb = cls._tokens(a), cls._tokens(b)
        if not ta and not tb:
            return 1.0
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / len(ta | tb)

    def _is_invalid(self, answer: str, current: str, prior_answers: Iterable[str]) -> tuple[bool, str]:
        if not answer or not answer.strip():
            return True, "empty"
        norm = self._normalize_text(answer)
        if len(norm) < 8:
            return True, "too_short"

        # explicit epistemic stop signals
        stop_markers = (
            "insufficient evidence",
            "cannot determine",
            "can't determine",
            "not enough information",
            "unknown from the available information",
        )
        if any(m in norm for m in stop_markers):
            return False, "insufficient_evidence"

        if self._similarity(answer, current) >= self.similarity_threshold:
            return True, "repeats_current_problem"

        for prev in prior_answers:
            if self._similarity(answer, prev) >= self.similarity_threshold:
                return True, "repeats_prior_answer"

        return False, ""

    def _base_prompt(self, original_problem: str, current_problem: str, level: int) -> str:
        return (
            f"You are performing causal analysis, level {level} of at most {self.max_depth}.\n"
            f"Original problem: {original_problem}\n"
            f"Current problem/cause to explain: {current_problem}\n\n"
            "Return exactly one concise upstream cause. It must be concrete, causally relevant, "
            "and non-redundant. Do not merely paraphrase the current problem. "
            "If the available information does not support a further cause, return exactly: "
            "INSUFFICIENT EVIDENCE"
        )

    def _repair_prompt(
        self,
        original_problem: str,
        current_problem: str,
        invalid_answer: str,
        invalid_reason: str,
        level: int,
        prior_answers: Sequence[str],
    ) -> str:
        prior = " | ".join(prior_answers[-4:]) if prior_answers else "(none)"
        return (
            f"Repair a failed causal-analysis step at level {level}.\n"
            f"Original problem: {original_problem}\n"
            f"Current problem/cause: {current_problem}\n"
            f"Invalid answer: {invalid_answer}\n"
            f"Why invalid: {invalid_reason}\n"
            f"Recent prior causes: {prior}\n\n"
            "Return exactly one different, concrete upstream cause. "
            "Do not paraphrase or repeat prior causes. "
            "If no defensible deeper cause is supported, return exactly: INSUFFICIENT EVIDENCE"
        )

    def _call_with_fallbacks(self, prompt: str, result: TwelveWhysResult) -> tuple[str, str, int]:
        last_exc = None
        total_attempts = 0
        for idx, caller in enumerate(self.callers):
            for attempt in range(1, self.retries_per_caller + 1):
                total_attempts += 1
                try:
                    out = caller(prompt)
                    if not isinstance(out, str):
                        raise TypeError(f"{caller.name} returned non-string output")
                    if idx > 0:
                        result.degraded = True
                    return out.strip(), caller.name, total_attempts
                except Exception as exc:
                    last_exc = exc
                    result.errors.append(f"{caller.name} attempt {attempt}: {type(exc).__name__}: {exc}")
                    if self.retry_delay_seconds:
                        time.sleep(self.retry_delay_seconds)
            # try next fallback
        raise AllCallersFailed(str(last_exc) if last_exc else "all callers failed")

    def run(self, problem: str) -> TwelveWhysResult:
        if not isinstance(problem, str) or not problem.strip():
            raise ValueError("problem must be a non-empty string")

        original = problem.strip()
        current = original
        result = TwelveWhysResult(original_problem=original)
        prior_answers: List[str] = []

        for level in range(1, self.max_depth + 1):
            prompt = self._base_prompt(original, current, level)
            try:
                answer, caller_name, attempts = self._call_with_fallbacks(prompt, result)
            except AllCallersFailed:
                result.stopped_reason = "all_callers_failed"
                break

            invalid, reason = self._is_invalid(answer, current, prior_answers)

            if reason == "insufficient_evidence":
                result.stopped_reason = "insufficient_evidence"
                break

            repaired = False
            if invalid and self.repair_invalid_steps:
                repair_prompt = self._repair_prompt(
                    original, current, answer, reason, level, prior_answers
                )
                try:
                    repaired_answer, repaired_caller, repair_attempts = self._call_with_fallbacks(repair_prompt, result)
                    attempts += repair_attempts
                    repaired_invalid, repaired_reason = self._is_invalid(
                        repaired_answer, current, prior_answers
                    )
                    if repaired_reason == "insufficient_evidence":
                        result.stopped_reason = "insufficient_evidence"
                        break
                    if repaired_invalid:
                        result.stopped_reason = f"invalid_step_after_repair:{repaired_reason}"
                        break
                    answer = repaired_answer
                    caller_name = repaired_caller
                    repaired = True
                except AllCallersFailed:
                    result.stopped_reason = "all_callers_failed_during_repair"
                    break
            elif invalid:
                result.stopped_reason = f"invalid_step:{reason}"
                break

            step = WhyStep(
                level=level,
                question=current,
                answer=answer,
                caller_name=caller_name,
                attempts=attempts,
                repaired=repaired,
            )
            result.steps.append(step)
            prior_answers.append(answer)
            current = answer

        if not result.stopped_reason:
            result.stopped_reason = "max_depth_reached"

        return result
