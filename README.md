# Function-Level Execution Feedback for Code Preference Optimization

**Accepted to Findings of EMNLP 2026.**

Step-KTODER brings process supervision to code generation by defining steps as module-level functions. It decomposes reference programs, generates execution-based unit tests for each function, samples on-policy candidates, and trains with both outcome-level and function-level correctness labels.

## Setup

```bash
conda env create -f environment.yml
conda activate stepktoder
```

## Data Construction Pipeline

Download the TACO and function-based APPS training splits:

```bash
python -m stepktoder.data.download_taco --output-dir data/taco --split train
python -m stepktoder.data.download_apps --output-dir data/apps --split train
```

Run Steps 1-7 for TACO, then repeat them with `DATASET_PATH=data/apps/train` and `ARTIFACT_DIR="${ARTIFACT_ROOT}/apps"`.

```bash
export DECOMPOSITION_MODEL=Qwen/Qwen2.5-Coder-32B-Instruct-AWQ
export TARGET_MODEL=MODEL_NAME_OR_PATH
export ARTIFACT_ROOT=ARTIFACT_OUTPUT_PATH
export CUDA_VISIBLE_DEVICES=GPU_IDS

export DATASET_PATH=data/taco/train
export ARTIFACT_DIR="${ARTIFACT_ROOT}/taco"
mkdir -p "${ARTIFACT_DIR}"
```

### 1. Decompose Reference Programs

```bash
python -m stepktoder.pipeline.decompose \
  --dataset-path "${DATASET_PATH}" \
  --output-file "${ARTIFACT_DIR}/decompositions.json" \
  --model "${DECOMPOSITION_MODEL}" \
  --tensor-parallel-size 2
```

### 2. Validate Decompositions

```bash
python -m stepktoder.pipeline.validate_programs \
  "${ARTIFACT_DIR}/decompositions.json" \
  --dataset-path "${DATASET_PATH}" \
  --output "${ARTIFACT_DIR}/decompositions.validated.jsonl" \
  --results-output "${ARTIFACT_DIR}/decomposition_results.json"
```

### 3. Generate Function-Level Unit Tests

```bash
python -m stepktoder.pipeline.generate_unit_tests \
  --decomposed-file "${ARTIFACT_DIR}/decompositions.json" \
  --eval-results "${ARTIFACT_DIR}/decomposition_results.json" \
  --dataset-path "${DATASET_PATH}" \
  --output-file "${ARTIFACT_DIR}/unit_tests.jsonl" \
  --model "${DECOMPOSITION_MODEL}" \
  --tensor-parallel-size 2
```

### 4. Validate Unit Tests

```bash
python -m stepktoder.pipeline.validate_unit_tests \
  --input "${ARTIFACT_DIR}/unit_tests.jsonl" \
  --output "${ARTIFACT_DIR}/unit_tests.validated.jsonl"
```

### 5. Generate Candidates and Function Labels

```bash
python -m stepktoder.pipeline.generate_candidates \
  --unit-tests-file "${ARTIFACT_DIR}/unit_tests.validated.jsonl" \
  --dataset-path "${DATASET_PATH}" \
  --output-file "${ARTIFACT_DIR}/candidates.all.jsonl" \
  --model "${TARGET_MODEL}" \
  --tensor-parallel-size 2 \
  --num-candidates 8 \
  --temperature 0.4 \
  --top-p 0.95
```

### 6. Validate Whole Programs

```bash
python -m stepktoder.pipeline.validate_programs \
  "${ARTIFACT_DIR}/candidates.all.jsonl" \
  --dataset-path "${DATASET_PATH}" \
  --output "${ARTIFACT_DIR}/candidates.validated.jsonl"
```

### 7. Select Training Candidates

```bash
python -m stepktoder.pipeline.select_candidates \
  --input "${ARTIFACT_DIR}/candidates.validated.jsonl" \
  --output "${ARTIFACT_DIR}/candidates.selected.jsonl"
```

### 8. Build KTO and Step-KTO Data

After completing Steps 1-7 for both TACO and APPS:

```bash
mkdir -p "${ARTIFACT_ROOT}/training"

python -m stepktoder.pipeline.build_dataset \
  --taco-dataset data/taco/train \
  --taco-unit-tests "${ARTIFACT_ROOT}/taco/unit_tests.validated.jsonl" \
  --taco-candidates "${ARTIFACT_ROOT}/taco/candidates.selected.jsonl" \
  --apps-dataset data/apps/train \
  --apps-unit-tests "${ARTIFACT_ROOT}/apps/unit_tests.validated.jsonl" \
  --apps-candidates "${ARTIFACT_ROOT}/apps/candidates.selected.jsonl" \
  --with-references-output "${ARTIFACT_ROOT}/training/stepkto_with_references.jsonl" \
  --on-policy-output "${ARTIFACT_ROOT}/training/stepkto_on_policy.jsonl" \
  --min-supervised-steps 2
```

### 9. Build DPO Data

```bash
python -m stepktoder.pipeline.build_dpo_pairs \
  --input "${ARTIFACT_ROOT}/training/stepkto_with_references.jsonl" \
  --output "${ARTIFACT_ROOT}/training/dpo_pairs.jsonl"
```

The resulting files under `${ARTIFACT_ROOT}/training/` are:

- `stepkto_with_references.jsonl`: reference anchors and selected on-policy candidates;
- `stepkto_on_policy.jsonl`: selected on-policy candidates only;
- `dpo_pairs.jsonl`: DPO pairs with generated positives when available and validated references as the positive fallback.

Step-KTO/KTO rows contain `prompt`, `answer`, `outcome_label`, `step_names`, `step_labels`, and `step_masks`. DPO rows contain `prompt`, `chosen`, and `rejected`.
## Training

```bash
export MODEL=MODEL_NAME_OR_PATH
export ARTIFACT_ROOT=ARTIFACT_OUTPUT_PATH
export CUDA_VISIBLE_DEVICES=GPU_IDS

torchrun --standalone --nproc-per-node 2 \
  -m stepktoder.training.train_stepkto \
  --method stepkto \
  --dataset "${ARTIFACT_ROOT}/training/stepkto_with_references.jsonl" \
  --model "${MODEL}" \
  --output-dir CHECKPOINT_OUTPUT_PATH/stepkto
```
## Citation

If you find this repo useful, please cite:

```bibtex
@misc{nechnech2026functionlevelexecutionfeedbackcode,
  title={Function-Level Execution Feedback for Code Preference Optimization},
  author={Idris Nechnech and Sehwan Kim and Jimin Seo and Yeongoon Kim and Minhae Oh and Sangwoo Hong and Jungwoo Lee},
  year={2026},
  eprint={2608.23632},
  archivePrefix={arXiv},
  primaryClass={cs.AI},
  url={https://arxiv.org/abs/2608.23632}
}
```

The BibTeX entry will be added soon.
