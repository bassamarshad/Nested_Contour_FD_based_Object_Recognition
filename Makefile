COMPOSE_GPU := docker compose -f docker-compose.yml -f docker-compose.gpu.yml

.PHONY: build build-dev build-app lint format test health verify-hardened benchmark shell check clean \
        serve serve-gpu benchmark-accel benchmark-accel-gpu \
        build-gpu lint-gpu test-gpu health-gpu verify-hardened-gpu benchmark-gpu \
        cache-dinov2-gpu cache-gdino-sam2-gpu cache-yolo-gpu \
        benchmark-dinov2-gpu benchmark-fpn-gpu benchmark-matrix-gpu benchmark-industrial-gpu \
        shell-gpu check-gpu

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
	docker compose run --rm --entrypoint sh -v /tmp/hfor_vh_data:/data:ro -v /tmp/hfor_vh_models:/models:ro app -c 'FIRST_IMG=$$(ls /data/images/*.png | head -n 1) && hfor pipeline verify --model-dir /models/pipeline >/dev/null && hfor localize run --image "$$FIRST_IMG" --backend neural_fpn --weights /models/fpn_localizer.pt --output-dir /tmp/vh_loc_out >/dev/null && test -d /tmp/vh_loc_out && hfor bank score --bank-dir /models/bank --image "$$FIRST_IMG" --backend neural_fpn --fpn-weights /models/fpn_localizer.pt --output-dir /tmp/vh_bank_out >/dev/null && test -s /tmp/vh_bank_out/score_summary.json && hfor inspect --model-dir /models/pipeline --image "$$FIRST_IMG" --backend neural_fpn --fpn-weights /models/fpn_localizer.pt --output-dir /tmp/vh_inspect_out --save-overlay --save-panel >/dev/null && test -s /tmp/vh_inspect_out/inspect_summary.json && hfor worker --model-dir /models/pipeline --input-dir /data/images --output-dir /tmp/vh_worker_out --backend neural_fpn --fpn-weights /models/fpn_localizer.pt --once >/dev/null && test -s /tmp/vh_worker_out/batch_report.json && python -c "import json, threading, time, urllib.request; from pathlib import Path; import uvicorn; from hfor.localization import LocalizationBackend; from hfor.serving import ServingConfig, create_app; cfg=ServingConfig(model_dir=Path(\"/models/pipeline\"), backend=LocalizationBackend.NEURAL_FPN, fpn_weights=Path(\"/models/fpn_localizer.pt\"), device=\"cpu\"); srv=uvicorn.Server(uvicorn.Config(create_app(cfg), host=\"127.0.0.1\", port=18080, log_level=\"error\")); t=threading.Thread(target=srv.run, daemon=True); t.start(); [time.sleep(0.2) for _ in range(50) if not srv.started]; h=json.loads(urllib.request.urlopen(\"http://127.0.0.1:18080/health\", timeout=5).read()); assert h[\"ready\"] and h[\"checksums_verified\"]; r=json.loads(urllib.request.urlopen(\"http://127.0.0.1:18080/ready\", timeout=5).read()); assert r[\"ready\"]; srv.should_exit=True; t.join(timeout=5)" && hfor benchmark --mode dataset --data-dir /data --backend oracle --image-size 256 --canvas-size 128 --jepa-epochs 20 --no-ablation --output-dir /tmp/vh_bench_out >/dev/null && test -s /tmp/vh_bench_out/benchmark_report.json && test -s /tmp/vh_bench_out/benchmark_report.md'
	rm -rf /tmp/hfor_vh_ind_src /tmp/hfor_vh_ind_data && mkdir -p /tmp/hfor_vh_ind_src /tmp/hfor_vh_ind_data
	docker compose run --rm -v /tmp/hfor_vh_ind_src:/ind_src dev python -c "import cv2, numpy as np; from pathlib import Path; r=Path('/ind_src/tile'); [((r/d).mkdir(parents=True, exist_ok=True)) for d in ('train','val','test_anomaly','masks')]; rng=np.random.default_rng(7); img=np.clip(128+rng.normal(0,6,(128,128,3)),0,255).astype(np.uint8); cv2.imwrite(str(r/'train/g0.png'), img); cv2.imwrite(str(r/'train/g1.png'), np.clip(128+rng.normal(0,6,(128,128,3)),0,255).astype(np.uint8)); cv2.imwrite(str(r/'val/v0.png'), np.clip(128+rng.normal(0,6,(128,128,3)),0,255).astype(np.uint8)); bad=img.copy(); bad[40:70,40:70]=[20,20,235]; cv2.imwrite(str(r/'test_anomaly/a0.png'), bad); m=np.zeros((128,128),dtype=np.uint8); m[40:70,40:70]=255; cv2.imwrite(str(r/'masks/a0_mask.png'), m)"
	docker compose run --rm -v /tmp/hfor_vh_ind_src:/ind_src:ro -v /tmp/hfor_vh_ind_data:/out dev hfor dataset ingest-folder --source /ind_src --output /out --mask-mode full_frame >/dev/null
	docker compose run --rm --entrypoint sh -v /tmp/hfor_vh_ind_data:/data:ro app -c 'hfor dataset inspect --dataset-dir /data --verify-files >/dev/null && hfor benchmark --mode dataset --data-dir /data --backend oracle --image-size 256 --canvas-size 128 --jepa-epochs 5 --no-ablation --output-dir /tmp/vh_ind_bench >/dev/null && test -s /tmp/vh_ind_bench/benchmark_report.json'
	rm -rf /tmp/hfor_vh_data /tmp/hfor_vh_models /tmp/hfor_vh_ind_src /tmp/hfor_vh_ind_data

benchmark:
	docker compose run --rm dev hfor benchmark --mode all --output-dir /tmp/hfor_benchmark

serve:
	docker compose up --build serve

serve-gpu:
	$(COMPOSE_GPU) up --build serve

benchmark-accel:
	docker compose run --rm dev hfor benchmark-accel --device cpu --output-dir /tmp/hfor_accel_cpu

benchmark-accel-gpu:
	$(COMPOSE_GPU) run --rm -v /tmp/hfor_models:/models:ro dev hfor benchmark-accel --pretrained --device cuda:0 --compile --output-dir /tmp/hfor_accel_gpu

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
	$(COMPOSE_GPU) run --rm --entrypoint sh -v /tmp/hfor_vh_data:/data:ro -v /tmp/hfor_vh_models:/models:ro app -c 'FIRST_IMG=$$(ls /data/images/*.png | head -n 1) && hfor pipeline verify --model-dir /models/pipeline >/dev/null && hfor localize run --image "$$FIRST_IMG" --backend neural_fpn --weights /models/fpn_localizer.pt --output-dir /tmp/vh_loc_out >/dev/null && test -d /tmp/vh_loc_out && hfor bank score --bank-dir /models/bank --image "$$FIRST_IMG" --backend neural_fpn --fpn-weights /models/fpn_localizer.pt --output-dir /tmp/vh_bank_out >/dev/null && test -s /tmp/vh_bank_out/score_summary.json && hfor inspect --model-dir /models/pipeline --image "$$FIRST_IMG" --backend neural_fpn --fpn-weights /models/fpn_localizer.pt --output-dir /tmp/vh_inspect_out --save-overlay --save-panel >/dev/null && test -s /tmp/vh_inspect_out/inspect_summary.json && hfor worker --model-dir /models/pipeline --input-dir /data/images --output-dir /tmp/vh_worker_out --backend neural_fpn --fpn-weights /models/fpn_localizer.pt --once >/dev/null && test -s /tmp/vh_worker_out/batch_report.json && python -c "import json, threading, time, urllib.request; from pathlib import Path; import uvicorn; from hfor.localization import LocalizationBackend; from hfor.serving import ServingConfig, create_app; cfg=ServingConfig(model_dir=Path(\"/models/pipeline\"), backend=LocalizationBackend.NEURAL_FPN, fpn_weights=Path(\"/models/fpn_localizer.pt\"), device=\"cuda:0\"); srv=uvicorn.Server(uvicorn.Config(create_app(cfg), host=\"127.0.0.1\", port=18080, log_level=\"error\")); t=threading.Thread(target=srv.run, daemon=True); t.start(); [time.sleep(0.2) for _ in range(50) if not srv.started]; h=json.loads(urllib.request.urlopen(\"http://127.0.0.1:18080/health\", timeout=5).read()); assert h[\"ready\"] and h[\"checksums_verified\"]; r=json.loads(urllib.request.urlopen(\"http://127.0.0.1:18080/ready\", timeout=5).read()); assert r[\"ready\"]; srv.should_exit=True; t.join(timeout=5)" && hfor benchmark --mode dataset --data-dir /data --backend oracle --image-size 256 --canvas-size 128 --jepa-epochs 20 --no-ablation --output-dir /tmp/vh_bench_out >/dev/null && test -s /tmp/vh_bench_out/benchmark_report.json && test -s /tmp/vh_bench_out/benchmark_report.md'
	rm -rf /tmp/hfor_vh_ind_src /tmp/hfor_vh_ind_data && mkdir -p /tmp/hfor_vh_ind_src /tmp/hfor_vh_ind_data
	$(COMPOSE_GPU) run --rm -v /tmp/hfor_vh_ind_src:/ind_src dev python -c "import cv2, numpy as np; from pathlib import Path; r=Path('/ind_src/tile'); [((r/d).mkdir(parents=True, exist_ok=True)) for d in ('train','val','test_anomaly','masks')]; rng=np.random.default_rng(7); img=np.clip(128+rng.normal(0,6,(128,128,3)),0,255).astype(np.uint8); cv2.imwrite(str(r/'train/g0.png'), img); cv2.imwrite(str(r/'train/g1.png'), np.clip(128+rng.normal(0,6,(128,128,3)),0,255).astype(np.uint8)); cv2.imwrite(str(r/'val/v0.png'), np.clip(128+rng.normal(0,6,(128,128,3)),0,255).astype(np.uint8)); bad=img.copy(); bad[40:70,40:70]=[20,20,235]; cv2.imwrite(str(r/'test_anomaly/a0.png'), bad); m=np.zeros((128,128),dtype=np.uint8); m[40:70,40:70]=255; cv2.imwrite(str(r/'masks/a0_mask.png'), m)"
	$(COMPOSE_GPU) run --rm -v /tmp/hfor_vh_ind_src:/ind_src:ro -v /tmp/hfor_vh_ind_data:/out dev hfor dataset ingest-folder --source /ind_src --output /out --mask-mode full_frame >/dev/null
	$(COMPOSE_GPU) run --rm --entrypoint sh -v /tmp/hfor_vh_ind_data:/data:ro app -c 'hfor dataset inspect --dataset-dir /data --verify-files >/dev/null && hfor benchmark --mode dataset --data-dir /data --backend oracle --image-size 256 --canvas-size 128 --jepa-epochs 5 --no-ablation --output-dir /tmp/vh_ind_bench >/dev/null && test -s /tmp/vh_ind_bench/benchmark_report.json'
	rm -rf /tmp/hfor_vh_data /tmp/hfor_vh_models /tmp/hfor_vh_ind_src /tmp/hfor_vh_ind_data

benchmark-gpu:
	$(COMPOSE_GPU) run --rm dev hfor benchmark --mode all --device cuda:0 --output-dir /tmp/hfor_benchmark

cache-dinov2-gpu:
	mkdir -p /tmp/hfor_models
	$(COMPOSE_GPU) run --rm -v /tmp/hfor_models:/models dev hfor models cache-dinov2 --model-name vit_small_patch14_dinov2.lvd142m --output-dir /models

cache-gdino-sam2-gpu:
	mkdir -p /tmp/hfor_models
	$(COMPOSE_GPU) run --rm -v /tmp/hfor_models:/models dev hfor models cache-gdino-sam2 --output-dir /models

cache-yolo-gpu:
	mkdir -p /tmp/hfor_models
	$(COMPOSE_GPU) run --rm -v /tmp/hfor_models:/models dev hfor models cache-yolo --output-dir /models --yolo-model yolo11n-seg.pt

benchmark-industrial-gpu:
	$(COMPOSE_GPU) run --rm -v /tmp/hfor_models:/models:ro -v /tmp/hfor_industrial_data:/data:ro dev hfor benchmark --mode dataset --data-dir /data --backend oracle --encoder dinov2 --dinov2-pretrained --dinov2-layers -4,-1 --dinov2-input-size $${DINOV2_SIZE:-224} --device cuda:0 --no-ablation --output-dir /tmp/hfor_benchmark_industrial

benchmark-dinov2-gpu:
	$(COMPOSE_GPU) run --rm -v /tmp/hfor_models:/models:ro dev hfor benchmark --mode all --backend oracle --encoder dinov2 --dinov2-pretrained --device cuda:0 --output-dir /tmp/hfor_benchmark_dinov2

benchmark-fpn-gpu:
	$(COMPOSE_GPU) run --rm dev hfor benchmark --mode all --backend neural_fpn --encoder multiscale_patch --device cuda:0 --output-dir /tmp/hfor_benchmark_fpn

benchmark-matrix-gpu:
	$(COMPOSE_GPU) run --rm -v /tmp/hfor_models:/models:ro dev hfor benchmark-compare --mode all --device cuda:0 --output-dir /tmp/hfor_benchmark_matrix

shell-gpu:
	$(COMPOSE_GPU) run --rm dev

check-gpu: lint-gpu test-gpu health-gpu
