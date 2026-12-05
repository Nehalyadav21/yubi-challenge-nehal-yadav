IMAGE ?= yubi-bond-engine:1.0.0
OUT   ?= $(CURDIR)/out

.PHONY: run build test bench price all local-install local-run local-test clean

## One command: build the container and run the end-to-end demo (price sample data + 100k-bond benchmark)
run: build
	mkdir -p "$(OUT)"
	docker run --rm -v "$(OUT):/app/out" $(IMAGE) run

build:
	docker build -t $(IMAGE) .

## Full automated test suite (unit, invariant/property-based, QuantLib parity, adversarial)
test: build
	docker run --rm --entrypoint python $(IMAGE) -m pytest

all: test run

## Price your own file: make price IN=path/to/bonds.csv [CURVE=curve.csv, in the same folder as IN]
price: build
	mkdir -p "$(OUT)"
	docker run --rm -v "$(OUT):/app/out" -v "$(abspath $(dir $(IN))):/in" $(IMAGE) \
	  price -i /in/$(notdir $(IN)) -o /app/out/results.csv $(if $(CURVE),--curve /in/$(notdir $(CURVE)),--curve /app/data/sample_curve.csv)

## Without Docker (Python 3.11+)
local-install:
	python3 -m pip install --require-hashes --only-binary=:all: -r requirements.lock

local-run:
	PYTHONPATH=src python3 -m bondengine run

local-test:
	PYTHONPATH=src python3 -m pytest

clean:
	rm -rf out .pytest_cache .hypothesis
