.PHONY: build build-dev build-app lint format test health benchmark verify-hardened shell check clean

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

benchmark:
	docker compose run --rm app benchmark --mode synthetic

verify-hardened:
	docker compose run --rm app health
	docker compose run --rm --entrypoint sh app -c "\
		(! touch /app/.ro_probe 2>/dev/null) && \
		hfor generate-dataset --output /tmp/vh_ds --golden-per-archetype 1 --nominal-per-archetype 2 --anomalies-per-type 1 >/dev/null && \
		hfor train-bank --dataset /tmp/vh_ds --output /tmp/vh_bank.json >/dev/null && \
		hfor inspect --input /tmp/vh_ds/images/octagonal_sign_nominal_val_000.png --bank /tmp/vh_bank.json --output-overlay /tmp/vh_nom.png --fail-on-anomaly >/dev/null && \
		hfor benchmark --mode all --data-dir /tmp/vh_ds --bank /tmp/vh_bank.json --no-multi-object --no-overlay --output-json /tmp/vh_bench.json"

shell:
	docker compose run --rm dev

check: lint test health

clean:
	docker compose down --remove-orphans
