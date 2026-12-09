.PHONY: up down logs test lint fmt e2e eval scale web eval-judged

up:            ## start the whole stack (http://localhost:8000)
	docker compose up -d --build
down:
	docker compose down
logs:
	docker compose logs -f --tail 100
scale:         ## e.g. make scale STAGE=worker-embedder N=3
	docker compose up -d --scale $(STAGE)=$(N)

lint:
	uv run ruff check packages apps && uv run ruff format --check packages apps
fmt:
	uv run ruff check --fix packages apps && uv run ruff format packages apps
test:          ## unit tests: no Docker, no network
	uv run pytest -m unit
integration:
	uv run pytest -m integration tests/integration
e2e:           ## needs `make up`
	uv run pytest -m e2e tests/e2e
eval:          ## retrieval + safety evals (deterministic)
	uv run python -m eval.retrieval_eval && uv run python -m eval.safety_eval && uv run --group eval pytest eval/deepeval -q
eval-judged:   ## + DeepEval LLM-judged metrics through the LiteLLM gateway (costs tokens)
	DEEPEVAL_JUDGE=1 DEEPEVAL_ANSWER_LLM=gateway uv run --group eval pytest eval/deepeval -q
web:
	cd apps/web && npm ci && npm run build
