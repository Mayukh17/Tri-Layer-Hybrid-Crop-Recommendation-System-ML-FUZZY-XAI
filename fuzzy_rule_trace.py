"""
Layer 3 – Fuzzy Rule Trace

Novel contribution: Traces the activation of fuzzy rules during inference
and generates natural-language explanations of the fuzzy reasoning process.

This is a unique XAI component that bridges fuzzy logic with interpretability,
showing how human-like reasoning contributed to the final decision.
"""

import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


class FuzzyRuleTrace:
    """Generates interpretable traces of fuzzy rule activation.

    Explains:
    - Which fuzzy rules fired and why
    - How soil/climate conditions mapped to linguistic terms
    - How rules competed to influence the final prediction
    """

    def __init__(self):
        pass

    def generate_trace(self, fuzzy_result, fused_result=None):
        """Generate a complete fuzzy reasoning trace.

        Args:
            fuzzy_result: dict from FuzzyInferenceSystem.infer()
            fused_result: dict from ConfidenceFusion.fuse() (optional)

        Returns:
            trace: dict containing:
                - condition_summary: natural-language condition description
                - rule_activations: list of (rule_text, activation) tuples
                - reasoning_chain: step-by-step reasoning explanation
                - confidence_explanation: why the system is confident/uncertain
                - fusion_explanation: how ML and fuzzy were combined
        """
        # ── Condition Summary ───────────────────────────────────────────
        condition_summary = fuzzy_result.get("description", "")

        # ── Rule Activations ────────────────────────────────────────────
        rule_activations = []
        for rule, strength in fuzzy_result.get("activated_rules", []):
            rule_activations.append({
                "rule_text": rule.to_string(),
                "activation": strength,
                "consequent": rule.consequent,
                "source": rule.source,
                "antecedents": rule.antecedents,
            })

        # ── Reasoning Chain ─────────────────────────────────────────────
        reasoning_chain = self._build_reasoning_chain(
            fuzzy_result, fused_result
        )

        # ── Confidence Explanation ──────────────────────────────────────
        confidence_explanation = self._explain_confidence(
            fuzzy_result, fused_result
        )

        # ── Fusion Explanation ──────────────────────────────────────────
        fusion_explanation = ""
        if fused_result:
            fusion_explanation = self._explain_fusion(fused_result)

        return {
            "condition_summary": condition_summary,
            "rule_activations": rule_activations,
            "reasoning_chain": reasoning_chain,
            "confidence_explanation": confidence_explanation,
            "fusion_explanation": fusion_explanation,
        }

    def trace_as_text(self, trace):
        """Convert trace to farmer-friendly natural language.

        Returns:
            text: multi-line human-readable explanation
        """
        lines = ["🧠 Fuzzy Reasoning Trace:", ""]

        # Conditions
        lines.append("📋 Current Conditions:")
        lines.append(f"   {trace['condition_summary']}")
        lines.append("")

        # Reasoning chain
        lines.append("🔗 Reasoning Steps:")
        for step in trace["reasoning_chain"]:
            lines.append(f"   {step}")
        lines.append("")

        # Top activated rules
        if trace["rule_activations"]:
            lines.append("📜 Active Rules:")
            for ra in trace["rule_activations"][:3]:
                source_label = "📊" if ra["source"] == "mined" else "👨‍🌾"
                lines.append(f"   {source_label} {ra['rule_text']}")
                lines.append(f"      Activation: {ra['activation']:.3f}")
            lines.append("")

        # Confidence
        lines.append(f"💡 {trace['confidence_explanation']}")

        # Fusion
        if trace["fusion_explanation"]:
            lines.append(f"🔀 {trace['fusion_explanation']}")

        return "\n".join(lines)

    # ── Private Methods ─────────────────────────────────────────────────────

    def _build_reasoning_chain(self, fuzzy_result, fused_result):
        """Build step-by-step reasoning explanation."""
        steps = []

        # Step 1: Input analysis
        dominant = fuzzy_result.get("dominant_terms", {})
        if dominant:
            key_conditions = []
            for feat, (term, degree) in list(dominant.items())[:4]:
                clean = term.replace("_", " ")
                key_conditions.append(f"{feat}={clean}")
            steps.append(f"Step 1: Observed conditions → {', '.join(key_conditions)}")

        # Step 2: Rule matching
        n_rules = len(fuzzy_result.get("activated_rules", []))
        steps.append(f"Step 2: {n_rules} fuzzy rules activated based on conditions")

        # Step 3: Fuzzy prediction
        fuzzy_pred = fuzzy_result.get("fuzzy_prediction", "?")
        fuzzy_conf = fuzzy_result.get("fuzzy_confidence", 0)
        steps.append(f"Step 3: Fuzzy reasoning suggests → {fuzzy_pred} "
                     f"(confidence: {fuzzy_conf:.1%})")

        # Step 4: Fusion (if available)
        if fused_result:
            ml_pred = fused_result.get("ml_prediction", "?")
            ml_conf = fused_result.get("ml_confidence", 0)
            steps.append(f"Step 4: ML model predicts → {ml_pred} "
                        f"(confidence: {ml_conf:.1%})")

            agreement = fused_result.get("agreement", False)
            if agreement:
                steps.append(f"Step 5: ML and Fuzzy agree → High reliability! ✓")
            else:
                alpha = fused_result.get("alpha_adaptive", 0.5)
                steps.append(f"Step 5: ML and Fuzzy disagree → "
                           f"Weighted fusion (α={alpha:.2f})")

            final = fused_result.get("fused_prediction", "?")
            final_conf = fused_result.get("fused_confidence", 0)
            steps.append(f"Step 6: Final recommendation → {final} "
                        f"(confidence: {final_conf:.1%})")

        return steps

    def _explain_confidence(self, fuzzy_result, fused_result):
        """Explain why the system is confident or uncertain."""
        if fused_result:
            conf = fused_result.get("fused_confidence", 0)
            agreement = fused_result.get("agreement", False)
            disagreement = fused_result.get("disagreement_score", 0)

            if conf > 0.8 and agreement:
                return ("HIGH confidence: Both ML and fuzzy strongly agree on this "
                       "recommendation. The soil and climate conditions clearly "
                       "match this crop's requirements.")
            elif conf > 0.6:
                return ("MODERATE confidence: The recommendation is likely suitable, "
                       "but some conditions are borderline. Consider monitoring "
                       "closely during the growing season.")
            else:
                return ("LOW confidence: The conditions don't strongly favor any "
                       "single crop. Consider consulting local agricultural experts "
                       "or testing with a small plot first.")
        else:
            conf = fuzzy_result.get("fuzzy_confidence", 0)
            if conf > 0.3:
                return f"Fuzzy confidence: {conf:.1%} – reasonable match found."
            else:
                return f"Fuzzy confidence: {conf:.1%} – weak match, exercise caution."

    def _explain_fusion(self, fused_result):
        """Explain how ML and fuzzy predictions were combined."""
        alpha = fused_result.get("alpha_adaptive", 0.5)
        agreement = fused_result.get("agreement", False)
        disagreement = fused_result.get("disagreement_score", 0)

        if agreement:
            return (f"Fusion: Both systems agree (α={alpha:.2f}). "
                   f"The recommendation is highly reliable.")
        elif alpha > 0.7:
            return (f"Fusion: ML weighted higher (α={alpha:.2f}) due to high "
                   f"ML confidence. Ensemble disagreement: {disagreement:.1%}")
        elif alpha < 0.4:
            return (f"Fusion: Fuzzy weighted higher (α={alpha:.2f}) due to ML "
                   f"uncertainty. Fuzzy reasoning provides important context.")
        else:
            return (f"Fusion: Balanced combination (α={alpha:.2f}). "
                   f"Both ML patterns and agronomic rules contributed.")
