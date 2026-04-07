from app.models.debate import DebateMessage

# Only the last N messages are included to keep token usage bounded.
_HISTORY_WINDOW = 6


def _format_history(history: list[DebateMessage]) -> str:
    if not history:
        return "(no previous exchanges yet)"
    lines = []
    for msg in history[-_HISTORY_WINDOW:]:
        label = "PRO" if msg.role == "pro" else "CONTRA"
        lines.append(f"[Round {msg.round} — {label}]: {msg.content}")
    return "\n\n".join(lines)


def build_pro_prompt(
    topic: str, history: list[DebateMessage], round_number: int
) -> str:
    history_text = _format_history(history)
    return (
        f"You are participating in a structured debate. Your role is to argue STRONGLY IN FAVOR of the following topic.\n\n"
        f"Topic: {topic}\n\n"
        f"This is round {round_number}. Previous exchanges:\n{history_text}\n\n"
        f"Respond to your opponent's last argument with a concise, persuasive rebuttal (3-5 sentences). "
        f"Stay focused on the topic. Do NOT repeat points already made."
    )


def build_contra_prompt(
    topic: str, history: list[DebateMessage], round_number: int
) -> str:
    history_text = _format_history(history)
    return (
        f"You are participating in a structured debate. Your role is to argue STRONGLY AGAINST the following topic.\n\n"
        f"Topic: {topic}\n\n"
        f"This is round {round_number}. Previous exchanges:\n{history_text}\n\n"
        f"Respond to your opponent's last argument with a concise, persuasive rebuttal (3-5 sentences). "
        f"Stay focused on the topic. Do NOT repeat points already made."
    )


def build_judge_prompt(topic: str, history: list[DebateMessage]) -> str:
    history_text = _format_history(history)
    return (
        f"You are an impartial judge evaluating a structured debate.\n\n"
        f"Topic: {topic}\n\n"
        f"Full debate transcript:\n{history_text}\n\n"
        f"Provide a structured verdict with the following sections:\n"
        f"1. **Winner** — state which side (PRO or CONTRA) was more convincing and why.\n"
        f"2. **Strongest argument** — quote or paraphrase the single most compelling point made.\n"
        f"3. **Weakest argument** — identify the least convincing argument from either side.\n"
        f"4. **Overall assessment** — 2-3 sentences summarising the quality of the debate."
    )
