# Write Your Own Evaluator

Custom evaluators subclass `BaseEvaluator` and return a `Score`. They are registered in the
evaluator registry so they can be used by name in `trusteval run` or `run_evaluation`.

```python
from trusteval import BaseEvaluator, Case, Score, ScoreStatus, Trace, register_evaluator


class WordCountMinEvaluator(BaseEvaluator):
    name = "min_words"
    version = "0.1.0"

    def __init__(self, min_words: int = 5) -> None:
        self.min_words = min_words

    def evaluate(self, case: Case, output: str, trace: Trace | None = None) -> Score:
        count = len(output.split())
        ok = count >= self.min_words
        return Score(
            evaluator=self.name,
            evaluator_version=self.version,
            value=1.0 if ok else 0.0,
            label="pass" if ok else "fail",
            status=ScoreStatus.OK,
            rationale=f"{count} words (min {self.min_words})",
        )


register_evaluator("min_words", WordCountMinEvaluator)
```

Guidelines:

- Use `ScoreStatus.OK` only when you actually measured the property. Return
  `ScoreStatus.SKIPPED` when required metadata is missing, and `ScoreStatus.FAILED` for
  parse/validation failures (never conflate those with a `fail` label, which is a measurement).
- Keep `name` and `version` stable and bump `version` when the scoring logic changes; both are
  persisted with every score.
- For LLM judges, implement the `JudgeClient` protocol (`model` attribute and
  `complete(prompt) -> JudgeRawResponse`) and use `RubricJudgeEvaluator`,
  `PairwiseJudgeEvaluator`, or `CachingJudgeClient` for schema-validated JSON grading.
- Plugin discovery also reads the `trusteval.evaluators` Python entry-point group, so a
  third-party package can expose evaluators without importing them in application code.
- Cover edge cases with unit tests; `Score.status` and missing metadata are the most common
  sources of silent mismeasurement.
