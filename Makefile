COMPOSE_GPU := docker compose -f docker-compose.yml -f docker-compose.gpu.yml

.PHONY: build build-dev build-app lint format test health verify-hardened shell check clean \
        build-gpu lint-gpu test-gpu health-gpu verify-hardened-gpu shell-gpu check-gpu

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

verify-hardened:
	docker compose run --rm app health
	docker compose run --rm --entrypoint sh app -c "\
		(! touch /app/.ro_probe 2>/dev/null) && \
		hfor version >/dev/null && \
		hfor schema --output /tmp/vh_schema.json >/dev/null && \
		test -s /tmp/vh_schema.json"
	rm -rf /tmp/hfor_vh_data && mkdir -p /tmp/hfor_vh_data
	docker compose run --rm -v /tmp/hfor_vh_data:/out dev hfor dataset generate --output-dir /out --image-size 256 --golden 1 --nominal 1 --anomalies 1 --include-pass1 >/dev/null
	docker compose run --rm -v /tmp/hfor_vh_data:/data:ro app dataset inspect --dataset-dir /data --verify-files >/dev/null
	rm -rf /tmp/hfor_vh_data

shell:
	docker compose run --rm dev

check: lint test health

clean:
	docker compose down --remove-orphans

build-gpu:
	$(COMPOSE_GPU) build dev app

lint-gpu:
	$(COMPOSE_GPU) run --rm lint

test-gpu:
	$(COMPOSE_GPU) run --rm test

health-gpu:
	$(COMPOSE_GPU) run --rm app health --require-cuda

verify-hardened-gpu:
	$(COMPOSE_GPU) run --rm app health --require-cuda
	$(COMPOSE_GPU) run --rm --entrypoint sh app -c "\
		(! touch /app/.ro_probe 2>/dev/null) && \
		hfor version >/dev/null && \
		hfor schema --output /tmp/vh_schema.json >/dev/null && \
		test -s /tmp/vh_schema.json"
	rm -rf /tmp/hfor_vh_data && mkdir -p /tmp/hfor_vh_data
	$(COMPOSE_GPU) run --rm -v /tmp/hfor_vh_data:/out dev hfor dataset generate --output-dir /out --image-size 256 --golden 1 --nominal 1 --anomalies 1 --include-pass1 >/dev/null
	$(COMPOSE_GPU) run --rm -v /tmp/hfor_vh_data:/data:ro app dataset inspect --dataset-dir /data --verify-files >/dev/null
	rm -rf /tmp/hfor_vh_data

shell-gpu:
	$(COMPOSE_GPU) run --rm dev

check-gpu: lint-gpu test-gpu health-gpu
