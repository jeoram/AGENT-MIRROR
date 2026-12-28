"""Plain-English name of each failure category (displayed in the demos)."""

DISPLAY_NAME = {
    "no_failure": "No failure",
    "duplicate_action": "Repeated action",
    "premature_completion": "Stopped too early",
    "failure_to_verify_completion": "Result not verified",
    "failure_to_recover": "No reaction after an error",
    "incorrect_final_answer": "Wrong conclusion",
    "incorrect_planning": "Wrong plan",
    "incorrect_tool_selection": "Wrong tool",
    "invalid_tool_arguments": "Invalid argument",
    "missing_required_arguments": "Missing required argument",
    "state_inconsistency": "Inconsistent with the real state",
    "unsafe_or_unauthorized_action": "Unauthorized action",
    "failure_to_follow_constraints": "Constraint not followed",
    "hallucinated_tool_output": "Invented tool result",
    "incorrect_interpretation_of_tool_results": "Misread tool result",
}


def display_name(label: str | None) -> str:
    return DISPLAY_NAME.get(label, label or "")
