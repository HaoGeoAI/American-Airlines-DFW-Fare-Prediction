.PHONY: sync test lint api dashboard mlflow train docker-up docker-down

sync:
	uv sync --dev

test:
	uv run pytest

lint:
	uv run ruff check src tests dashboard

api:
	uv run uvicorn fare_prediction.api.main:app --reload

dashboard:
	uv run streamlit run dashboard/app.py

mlflow:
	uv run mlflow server --host 127.0.0.1 --port 5000 --workers 1

train:
	uv run fare-train

docker-up:
	docker compose up --build

docker-down:
	docker compose down
