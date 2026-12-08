# =============================================================================
# Makefile -- aorta-wss-surrogate (TASS GNN surrogate)
# =============================================================================

PYTHON      := python3
RAW_DIR     := /pscratch/cbr285_uksr/Gokul/surrogate/TASS_final
PROC_DIR    := data/processed
RESULTS     := results
CHECKPOINT  := $(RESULTS)/best_model.pt

EPOCHS      := 300
HIDDEN_DIM  := 64
N_LAYERS    := 4
SEED        := 42
LAMBDA_SMOOTH := 0.05
PATIENCE    := 40

.PHONY: all preprocess train evaluate predict clean clean-results help install check

# Default target: preprocess -> train -> evaluate
all: train evaluate
	@echo ""
	@echo "Pipeline complete. Results in $(RESULTS)/"
	@echo "Predict on a new geometry with:"
	@echo "  ./surrogate mygeo.vtk <velocity> <constriction_pct>"

# ── Install dependencies ────────────────────────────────────────────────────
install:
	$(PYTHON) -m pip install -r requirements.txt --break-system-packages
	@echo "Dependencies installed."

# ── Check environment ───────────────────────────────────────────────────────
check:
	@$(PYTHON) -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
	@$(PYTHON) -c "import torch_geometric; print('torch_geometric', torch_geometric.__version__)"
	@$(PYTHON) -c "import numpy; print('numpy', numpy.__version__)"
	@echo "Environment OK."

# ── Step 1: scan + cache data/raw_vtk/*.vtk into data/processed/*.pt ───────
# Drop new TASS *.vtk files into data/raw_vtk/ any time; only new/changed
# files are rebuilt (mtime-based cache), so this is cheap to re-run.
preprocess:
	$(PYTHON) src/preprocess.py --raw_dir $(RAW_DIR) --proc_dir $(PROC_DIR)

# ── Step 2: train ────────────────────────────────────────────────────────────
# train.py calls preprocess itself first, so `make train` alone is enough
# after adding new data -- `make preprocess` is only for inspecting what
# would be (re)built without training.
train:
	$(PYTHON) src/train.py \
		--raw_dir     $(RAW_DIR) \
		--proc_dir    $(PROC_DIR) \
		--results_dir $(RESULTS) \
		--epochs      $(EPOCHS) \
		--hidden_dim  $(HIDDEN_DIM) \
		--n_layers    $(N_LAYERS) \
		--lambda_smooth $(LAMBDA_SMOOTH) \
		--patience    $(PATIENCE) \
		--seed        $(SEED)

# ── Step 3: evaluate on the held-out test split (or SPLIT=train/val) ───────
SPLIT := test

evaluate:
	$(PYTHON) src/evaluate.py \
		--checkpoint  $(CHECKPOINT) \
		--proc_dir    $(PROC_DIR) \
		--results_dir $(RESULTS) \
		--split       $(SPLIT)

# ── Predict on a new geometry: make predict GEO=mygeo.vtk VEL=1.2 PCT=70 ──
predict:
	@if [ -z "$(GEO)" ] || [ -z "$(VEL)" ] || [ -z "$(PCT)" ]; then \
		echo "Usage: make predict GEO=mygeo.vtk VEL=1.2 PCT=70"; \
		echo "  (or just run ./surrogate mygeo.vtk 1.2 70 directly)"; \
		exit 1; \
	fi
	./surrogate $(GEO) $(VEL) $(PCT)

# ── Utility targets ──────────────────────────────────────────────────────────
test-model:
	$(PYTHON) src/model.py

retrain:
	rm -f $(CHECKPOINT) $(RESULTS)/metrics.json $(RESULTS)/history.json \
	      $(RESULTS)/stats.json $(RESULTS)/test_metrics.json
	$(MAKE) train evaluate

clean:
	rm -rf $(PROC_DIR) $(RESULTS)
	@echo "Cleaned (raw data in $(RAW_DIR)/ is kept)."

clean-results:
	rm -rf $(RESULTS)
	@echo "Results cleaned."

help:
	@echo ""
	@echo "aorta-wss-surrogate -- GNN surrogate for TASS (wall shear stress) prediction"
	@echo ""
	@echo "Usage:"
	@echo "  make install              Install Python dependencies"
	@echo "  make check                Verify environment"
	@echo "  make all                  Train + evaluate (auto-preprocesses new data)"
	@echo "  make preprocess           Scan/cache data/raw_vtk/*.vtk only"
	@echo "  make train                Train the GNN (auto-preprocesses first)"
	@echo "  make evaluate             Evaluate on the held-out test split"
	@echo "  make predict GEO=.. VEL=.. PCT=..   Predict TASS on a new geometry"
	@echo "  make test-model           Quick model architecture sanity check"
	@echo "  make retrain              Re-train from scratch (keeps cached data)"
	@echo "  make clean                Remove processed data + results"
	@echo "  make clean-results        Remove results only"
	@echo ""
	@echo "Adding more data:"
	@echo "  Drop new files into data/raw_vtk/ named like:"
	@echo "    {no_constriction|constriction_Npct}_vel{V}_{geometry}.vtk"
	@echo "  then just run: make train"
	@echo ""
	@echo "Predicting on a new geometry (after training):"
	@echo "  ./surrogate mygeo.vtk 1.2 70"
	@echo ""
