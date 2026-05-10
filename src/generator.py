"""Prompt candidate generation — 7 strategies + mutation functions."""

from dataclasses import dataclass

from src.schemas import TestCase


@dataclass
class PromptCandidate:
    prompt_text: str
    strategy: str


def _zero_shot(task: str, cases: list[TestCase]) -> str:
    return task


def _chain_of_thought(task: str, cases: list[TestCase]) -> str:
    return f"{task}\n\nThink step by step before answering."


def _few_shot(task: str, cases: list[TestCase]) -> str:
    examples = "\n".join(
        f"Input: {c.input}\nOutput: {c.expected_output}" for c in cases[:2]
    )
    return f"{task}\n\nExamples:\n{examples}"


def _structured(task: str, cases: list[TestCase]) -> str:
    return (
        f"## Task\n{task}\n\n"
        "## Instructions\nProvide a clear, accurate, and concise answer.\n\n"
        "## Output Format\nRespond directly with the answer."
    )


def _expert(task: str, cases: list[TestCase]) -> str:
    return f"You are a world-class expert. {task}\n\nProvide your precise expert answer."


def _concise(task: str, cases: list[TestCase]) -> str:
    return f"{task.strip()} Be brief and direct."


def _role_play(task: str, cases: list[TestCase]) -> str:
    return (
        f"Imagine you are an AI assistant tasked with the following: {task}\n\n"
        "Respond with confidence and clarity."
    )


STRATEGY_FUNCS: dict[str, callable] = {
    "zero_shot": _zero_shot,
    "chain_of_thought": _chain_of_thought,
    "few_shot": _few_shot,
    "structured": _structured,
    "expert": _expert,
    "concise": _concise,
    "role_play": _role_play,
}

MUTATIONS: dict[str, callable] = {
    "add_cot": lambda p: p + "\n\nThink step by step.",
    "add_format": lambda p: p + "\n\nFormat your answer clearly and precisely.",
    "add_confidence": lambda p: "Be precise and expert-level accurate.\n\n" + p,
    "add_examples_hint": lambda p: p + "\n\nUse clear examples if needed.",
}


def generate_candidates(
    task: str,
    cases: list[TestCase],
    strategies: list[str] | None = None,
) -> list[PromptCandidate]:
    selected = strategies or list(STRATEGY_FUNCS.keys())
    candidates = []
    for name in selected:
        fn = STRATEGY_FUNCS.get(name)
        if fn:
            candidates.append(PromptCandidate(
                prompt_text=fn(task, cases),
                strategy=name,
            ))
    return candidates


def mutate_candidate(candidate: PromptCandidate) -> list[PromptCandidate]:
    results = []
    for mut_name, mut_fn in MUTATIONS.items():
        results.append(PromptCandidate(
            prompt_text=mut_fn(candidate.prompt_text),
            strategy=f"{candidate.strategy}+{mut_name}",
        ))
    return results
