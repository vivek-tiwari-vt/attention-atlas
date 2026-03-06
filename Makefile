.PHONY: up down api web test-api benchmark scenarios

up:
	docker compose up --build

down:
	docker compose down

api:
	cd apps/api && uvicorn attention_atlas.main:app --reload --host 0.0.0.0 --port 8000

web:
	cd apps/web && npm install && npm run dev

test-api:
	cd apps/api && pytest -q

benchmark:
	cd apps/api && python benchmarks/run_benchmarks.py

scenarios:
	cd apps/api && python scripts/run_real_scenarios.py
