# core/engine/evaluator.py
from __future__ import annotations

from typing import Any, Dict

from core.evaluation.llm_judge import ConvictionScorer

try:
    from evals.graders.llm_judge import grade_answer
except Exception:  # pragma: no cover - defensive fallback when optional eval deps are absent
    def grade_answer(prompt: str, output: str, golden_ref: str) -> float:
        if not output or not golden_ref:
            return 0.0
        ref_tokens = {tok for tok in golden_ref.lower().split() if len(tok) > 3}
        if not ref_tokens:
            return 1.0 if golden_ref.lower() in output.lower() else 0.0
        out_lower = output.lower()
        hits = sum(1 for tok in ref_tokens if tok in out_lower)
        return round(hits / len(ref_tokens), 4)


class EvaluatorKernel:
    """Two-stage conviction + logic validator with meta-judge escalation."""

    def __init__(self, golden_dataset: Dict[str, Any]):
        self.scorer = ConvictionScorer()
        self.golden_dataset = golden_dataset

    def trigger_meta_judge(self, prompt: str, output: str, golden_ref: str) -> Dict[str, Any]:
        conviction = self.scorer.score(output)
        logic_score = grade_answer(prompt, output, golden_ref)
        blended = round(0.5 * float(conviction.get("score", 0.0)) + 0.5 * float(logic_score), 4)
        status = "ACCEPTED" if blended >= 0.7 else "REVIEW_REQUIRED"
        return {
            "status": status,
            "score": blended,
            "conviction": conviction,
            "logic_score": logic_score,
            "meta_judge": "deterministic_fallback",
        }

    def run_full_validation(self, prompt: str, output: str, golden_ref: str) -> Dict[str, Any]:
        conviction = self.scorer.score(output)
        if conviction["score"] < 0.6:
            return {"status": "REJECTED", "reason": "Insufficient conviction/data", "conviction": conviction}

        logic_score = grade_answer(prompt, output, golden_ref)
        if logic_score < 0.5:
            return {"status": "REJECTED", "reason": "Logic failure", "score": logic_score}

        if logic_score < 1.0:
            return self.trigger_meta_judge(prompt, output, golden_ref)

        return {"status": "ACCEPTED", "score": logic_score}
