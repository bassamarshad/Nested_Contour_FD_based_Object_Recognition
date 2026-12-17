.PHONY: build build-dev build-app lint format test health shell check clean

build:
	docker compose build dev app

build-dev:
	docker compose build dev

build-app:
	docker compose build app

lint:
	docker compose run --rm lint

format:
	docker compose run --rm dev sh -c "ruff format src tests && ruff check --fix src tests"

test:
	docker compose run --rm test

health:
	docker compose run --rm app health

shell:
	docker compose run --rm dev

check: lint test health

clean:
	docker compose down --remove-orphans
