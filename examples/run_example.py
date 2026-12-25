"""Run the bundled example cases."""
from agent_eval_kit import EvalCase, evaluate

cases = [
    EvalCase(id="q1", query="refund policy?", retrieved_ids=["policy-refunds", "faq"], relevant_ids=["policy-refunds"], cited_ids=["policy-refunds"]),
    EvalCase(id="q2", query="reset password?", retrieved_ids=["account-help", "security"], relevant_ids=["security"], cited_ids=["security"]),
]

if __name__ == "__main__":
    print(evaluate(cases, k=5))
