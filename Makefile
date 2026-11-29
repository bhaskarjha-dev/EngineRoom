.PHONY: setup check test demo data eval eval-live bench quantize roofline cost slo up down audit step-test canary drift chaos report evidence gpu-status gpu-study clean

PYTHON ?= uv run python
TOFU ?= tofu
HELM ?= helm
CONFIG ?= bench/configs/smoke_vllm_qwen3_0.6b.yaml
SCENARIO ?= node-loss
TARGET ?= kind
SIMULATOR ?= 0
RUN ?= latest
ARGS ?= --phase all --resume

setup:
	uv sync --locked --python 3.13
	cd controller && go mod download

check:
	uv run ruff check src tests scripts
	uv run ruff format --check src tests scripts
	uv run pyrefly check
	uv lock --check
	$(PYTHON) scripts/check_hygiene.py
	cd controller && golangci-lint run && go vet ./... && go test -race ./api/... ./internal/registry/... ./internal/holdout/... ./internal/slo/...
	cd deploy/gateway/epp-plugin && golangci-lint run && go vet ./... && go test -race ./...
	$(TOFU) fmt -check -recursive deploy/terraform/
	$(TOFU) -chdir=deploy/terraform init -backend=false && $(TOFU) -chdir=deploy/terraform validate && $(TOFU) -chdir=deploy/terraform test
	$(HELM) lint deploy/chart

test:
	uv run pytest tests/unit tests/contract -v
	cd controller && ENVTEST_ASSETS="$$(setup-envtest use 1.37.0 --bin-dir $${HOME}/.local/share/kubebuilder-envtest -p path)" KUBEBUILDER_ASSETS="$$ENVTEST_ASSETS" go test -v ./...
	$(PYTHON) scripts/record_envtest.py

demo:
	SIMULATOR=1 $(PYTHON) -m engineroom.cli demo

data:
	$(PYTHON) -m engineroom.cli data

quantize:
	$(PYTHON) -m engineroom.cli quantize

eval:
	$(PYTHON) -m engineroom.cli eval --mode offline

eval-live:
	$(PYTHON) -m engineroom.cli eval --mode live

bench:
	SIMULATOR=$(SIMULATOR) $(PYTHON) -m engineroom.cli bench --config $(CONFIG)

roofline:
	$(PYTHON) -m engineroom.cli roofline

cost:
	$(PYTHON) -m engineroom.cli cost

slo:
	$(PYTHON) -m engineroom.cli slo

up:
	$(PYTHON) -m engineroom.cli up --target $(TARGET)

down:
	$(PYTHON) -m engineroom.cli down --target $(TARGET)

audit:
	$(PYTHON) -m engineroom.cli audit --target $(TARGET)

step-test:
	SIMULATOR=$(SIMULATOR) $(PYTHON) -m engineroom.cli step-test

canary:
	SIMULATOR=$(SIMULATOR) $(PYTHON) -m engineroom.cli canary

drift:
	$(PYTHON) -m engineroom.cli drift

chaos:
	SIMULATOR=$(SIMULATOR) $(PYTHON) -m engineroom.cli chaos --scenario $(SCENARIO)

report:
	$(PYTHON) -m engineroom.cli report

evidence:
	$(PYTHON) -m engineroom.cli evidence

gpu-status:
	$(PYTHON) scripts/run_gpu_study.py --phase status

gpu-study:
	$(PYTHON) scripts/run_gpu_study.py $(ARGS)

clean:
	rm -rf .pytest_cache .ruff_cache htmlcov .coverage controller/bin deploy/terraform/.terraform
