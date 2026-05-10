# Prompt Optimizer

Automated prompt engineering — iteratively improves prompts using **7 generation strategies**, **4 mutation operators**, and **5 evaluation metrics**. Built with FastAPI + Anthropic Claude.

## How It Works

```
Task + Test Cases
       │
       ▼
┌─────────────────┐
│   Generator     │  7 strategies: zero-shot, chain-of-thought,
│  (Phase 0)      │  few-shot, structured, expert, concise, role-play
└────────┬────────┘
         │ 7 prompt candidates
         ▼
┌─────────────────┐
│   Evaluator     │  5 metrics per test case:
│                 │  exact match · contains · token F1 · ROUGE-L · TF-IDF sim
└────────┬────────┘
         │ scored versions
         ▼
┌─────────────────┐
│   Optimizer     │  Take top-3 → apply 4 mutations → re-evaluate
│  (N iterations) │  Repeat N times, keep global best
└────────┬────────┘
         │
         ▼
   Best prompt + full history
```

## Quick Start

```bash
cp .env.example .env      # add ANTHROPIC_API_KEY
pip install -r requirements.txt
uvicorn main:app --reload
```

API docs: http://localhost:8000/docs

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check |
| GET | `/strategies` | List strategies and mutations |
| POST | `/optimize` | Run optimization |
| GET | `/runs` | List past runs |
| GET | `/runs/{id}` | Get run details |
| DELETE | `/runs/{id}` | Delete run |

## Example

```bash
curl -X POST http://localhost:8000/optimize \
  -H "Content-Type: application/json" \
  -d '{
    "task_description": "Answer the math question with just the number.",
    "test_cases": [
      {"input": "What is 6 * 7?", "expected_output": "42"},
      {"input": "What is 2 ** 8?", "expected_output": "256"}
    ],
    "iterations": 3
  }'
```

```json
{
  "run_id": "a3f9b2c1",
  "task_description": "Answer the math question with just the number.",
  "best_prompt": {
    "strategy": "chain_of_thought+add_format",
    "prompt_text": "Answer the math question with just the number.\n\nThink step by step before answering.\n\nFormat your answer clearly and precisely.",
    "scores": {
      "exact_match": 1.0,
      "contains_match": 1.0,
      "token_f1": 1.0,
      "rouge_l": 1.0,
      "semantic_sim": 1.0,
      "overall": 1.0
    }
  },
  "iterations_run": 3,
  "improvement": 0.12
}
```

## Strategies

| Strategy | Description |
|----------|-------------|
| `zero_shot` | Raw task description |
| `chain_of_thought` | + "Think step by step" |
| `few_shot` | + examples from test cases |
| `structured` | Sectioned with Task / Instructions / Format |
| `expert` | "You are a world-class expert..." framing |
| `concise` | Minimal, direct instruction |
| `role_play` | Persona-based framing |

## Metrics

| Metric | Weight | Description |
|--------|--------|-------------|
| Exact match | 30% | Case-insensitive string equality |
| Contains match | 20% | Expected string found in prediction |
| Token F1 | 20% | Token-level precision/recall F1 |
| ROUGE-L | 20% | Longest common subsequence |
| Semantic similarity | 10% | TF-IDF cosine similarity |

## Docker

```bash
docker compose up
```

## Tests

```bash
pytest tests/ -v   # 46 offline tests — no API key required
```

## Stack

- **LLM**: Anthropic Claude (with prompt caching on system prompt)
- **API**: FastAPI + Uvicorn
- **Metrics**: rouge-score, scikit-learn TF-IDF
- **Validation**: Pydantic v2
