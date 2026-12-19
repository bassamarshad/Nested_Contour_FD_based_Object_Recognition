COMPOSE_GPU := docker compose -f docker-compose.yml -f docker-compose.gpu.yml

.PHONY: build build-dev build-app lint format test health verify-hardened benchmark shell check clean \
        build-gpu lint-gpu test-gpu health-gpu verify-hardened-gpu benchmark-gpu \
        cache-dinov2-gpu benchmark-dinov2-gpu benchmark-fpn-gpu benchmark-matrix-gpu shell-gpu check-gpu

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
	rm -rf /tmp/hfor_vh_data /tmp/hfor_vh_models && mkdir -p /tmp/hfor_vh_data /tmp/hfor_vh_models
	docker compose run --rm -v /tmp/hfor_vh_data:/out dev hfor dataset generate --output-dir /out --image-size 256 --golden 1 --nominal 1 --anomalies 1 --include-pass1 >/dev/null
	docker compose run --rm -v /tmp/hfor_vh_data:/data:ro app dataset inspect --dataset-dir /data --verify-files >/dev/null
	docker compose run --rm -v /tmp/hfor_vh_data:/data:ro -v /tmp/hfor_vh_models:/out dev hfor localize train-fpn --dataset-dir /data --output-dir /out --epochs 12 --image-size 128 --base-channels 16 >/dev/null
	docker compose run --rm -v /tmp/hfor_vh_data:/data:ro -v /tmp/hfor_vh_models:/models dev hfor bank build --dataset-dir /data --output-dir /models/bank --backend neural_fpn --fpn-weights /models/fpn_localizer.pt --canvas-size 128 --tile-scales 32,64 >/dev/null
	docker compose run --rm -v /tmp/hfor_vh_data:/data:ro -v /tmp/hfor_vh_models:/models dev hfor pipeline build --dataset-dir /data --output-dir /models/pipeline --backend neural_fpn --fpn-weights /models/fpn_localizer.pt --jepa-epochs 20 --canvas-size 128 --tile-scales 32,64 >/dev/null
	docker compose run --rm --entrypoint sh -v /tmp/hfor_vh_data:/data:ro -v /tmp/hfor_vh_models:/models:ro app -c 'FIRST_IMG=$$(ls /data/images/*.png | head -n 1) && hfor localize run --image "$$FIRST_IMG" --backend neural_fpn --weights /models/fpn_localizer.pt --output-dir /tmp/vh_loc_out >/dev/null && test -d /tmp/vh_loc_out && hfor bank score --bank-dir /models/bank --image "$$FIRST_IMG" --backend neural_fpn --fpn-weights /models/fpn_localizer.pt --output-dir /tmp/vh_bank_out >/dev/null && test -s /tmp/vh_bank_out/score_summary.json && hfor inspect --model-dir /models/pipeline --image "$$FIRST_IMG" --backend neural_fpn --fpn-weights /models/fpn_localizer.pt --output-dir /tmp/vh_inspect_out --save-overlay --save-panel >/dev/null && test -s /tmp/vh_inspect_out/inspect_summary.json && hfor benchmark --mode dataset --data-dir /data --backend oracle --image-size 256 --canvas-size 128 --jepa-epochs 20 --no-ablation --output-dir /tmp/vh_bench_out >/dev/null && test -s /tmp/vh_bench_out/benchmark_report.json && test -s /tmp/vh_bench_out/benchmark_report.md'
	rm -rf /tmp/hfor_vh_data /tmp/hfor_vh_models

benchmark:
	docker compose run --rm dev hfor benchmark --mode all --output-dir /tmp/hfor_benchmark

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
	rm -rf /tmp/hfor_vh_data /tmp/hfor_vh_models && mkdir -p /tmp/hfor_vh_data /tmp/hfor_vh_models
	$(COMPOSE_GPU) run --rm -v /tmp/hfor_vh_data:/out dev hfor dataset generate --output-dir /out --image-size 256 --golden 1 --nominal 1 --anomalies 1 --include-pass1 >/dev/null
	$(COMPOSE_GPU) run --rm -v /tmp/hfor_vh_data:/data:ro app dataset inspect --dataset-dir /data --verify-files >/dev/null
	$(COMPOSE_GPU) run --rm -v /tmp/hfor_vh_data:/data:ro -v /tmp/hfor_vh_models:/out dev hfor localize train-fpn --dataset-dir /data --output-dir /out --epochs 12 --image-size 128 --base-channels 16 >/dev/null
	$(COMPOSE_GPU) run --rm -v /tmp/hfor_vh_data:/data:ro -v /tmp/hfor_vh_models:/models dev hfor bank build --dataset-dir /data --output-dir /models/bank --backend neural_fpn --fpn-weights /models/fpn_localizer.pt --canvas-size 128 --tile-scales 32,64 >/dev/null
	$(COMPOSE_GPU) run --rm -v /tmp/hfor_vh_data:/data:ro -v /tmp/hfor_vh_models:/models dev hfor pipeline build --dataset-dir /data --output-dir /models/pipeline --backend neural_fpn --fpn-weights /models/fpn_localizer.pt --jepa-epochs 20 --canvas-size 128 --tile-scales 32,64 >/dev/null
	$(COMPOSE_GPU) run --rm --entrypoint sh -v /tmp/hfor_vh_data:/data:ro -v /tmp/hfor_vh_models:/models:ro app -c 'FIRST_IMG=$$(ls /data/images/*.png | head -n 1) && hfor localize run --image "$$FIRST_IMG" --backend neural_fpn --weights /models/fpn_localizer.pt --output-dir /tmp/vh_loc_out >/dev/null && test -d /tmp/vh_loc_out && hfor bank score --bank-dir /models/bank --image "$$FIRST_IMG" --backend neural_fpn --fpn-weights /models/fpn_localizer.pt --output-dir /tmp/vh_bank_out >/dev/null && test -s /tmp/vh_bank_out/score_summary.json && hfor inspect --model-dir /models/pipeline --image "$$FIRST_IMG" --backend neural_fpn --fpn-weights /models/fpn_localizer.pt --output-dir /tmp/vh_inspect_out --save-overlay --save-panel >/dev/null && test -s /tmp/vh_inspect_out/inspect_summary.json && hfor benchmark --mode dataset --data-dir /data --backend oracle --image-size 256 --canvas-size 128 --jepa-epochs 20 --no-ablation --output-dir /tmp/vh_bench_out >/dev/null && test -s /tmp/vh_bench_out/benchmark_report.json && test -s /tmp/vh_bench_out/benchmark_report.md'
	rm -rf /tmp/hfor_vh_data /tmp/hfor_vh_models

benchmark-gpu:
	$(COMPOSE_GPU) run --rm dev hfor benchmark --mode all --device cuda:0 --output-dir /tmp/hfor_benchmark

cache-dinov2-gpu:
	mkdir -p /tmp/hfor_models
	$(COMPOSE_GPU) run --rm -v /tmp/hfor_models:/models dev hfor models cache-dinov2 --model-name vit_small_patch14_dinov2.lvd142m --output-dir /models

benchmark-dinov2-gpu:
	$(COMPOSE_GPU) run --rm -v /tmp/hfor_models:/models:ro dev hfor benchmark --mode all --backend oracle --encoder dinov2 --dinov2-pretrained --device cuda:0 --output-dir /tmp/hfor_benchmark_dinov2

benchmark-fpn-gpu:
	$(COMPOSE_GPU) run --rm dev hfor benchmark --mode all --backend neural_fpn --encoder multiscale_patch --device cuda:0 --output-dir /tmp/hfor_benchmark_fpn

benchmark-matrix-gpu:
	$(COMPOSE_GPU) run --rm -v /tmp/hfor_models:/models:ro dev hfor benchmark-compare --mode all --device cuda:0 --output-dir /tmp/hfor_benchmark_matrix

shell-gpu:
	$(COMPOSE_GPU) run --rm dev

check-gpu: lint-gpu test-gpu health-gpu
