# Dis-Chem Product Data Enrichment: open-model pipeline with local validation

Solution to the [Dis-Chem Product Data Enrichment Challenge](https://zindi.world/competitions/dischem-product-data-entichment-challenge) on Zindi.
The pipeline fills in ten catalogue fields (names, descriptions, ingredients, storage, variants, specifications, weight, dimensions, nutrition)
for 1,157 partially masked product records. It uses only the supplied data and open-weight models, and runs on one 16 GB GPU in 83 minutes.

**Author:** Botshelo Malatji ([@Botshel05](https://github.com/Botshel05))

| Submission | What changed | Public score |
|---|---|---|
| Rules only | Regex/HTML extraction of explicit facts | 0.4653 |
| v1 | + Qwen2.5-7B text model (fixed few-shot examples) | 0.6057 |
| v1 + post-processing | + classifier packaging, clean-up rules | 0.6040 |
| v2 | + pack photos + related products for all fields | 0.5983 |
| **v3 (selected)** | **Photos/related products only where they help (chosen by local validation)** | **0.6075** |
| v4 | + matched examples / source wording (small measured gain, within noise) | 0.6060 |

---

## 1. Approach

```
Test_Masked.csv ─┬─► baseline.py ─────────── explicit facts (spec tables, pack size, weight, dimensions, nutrition JSON)
                 │
                 ├─► llm_stage.py  (PLAIN) ── every product, record text only ──────────────────────┐
                 │                                                                                    ├─► combine.py ─► submission.csv
                 └─► vision_stage.py ─► llm_stage.py (RICH) ── products with NO description, plus:  ─┘
                     (pack photos)        · facts read from up to 2 pack photos
                                          · same-brand, same-range catalogue products ("siblings")
```

* **`baseline.py`** extracts only facts stated in the record (spec table, sizes in the name, nutrition JSON, ingredient/storage sections) and is used as the factual backbone. Numeric fields always come from here: the rule is that a supplied value is never overwritten by a model.
* **`llm_stage.py`** asks `Qwen/Qwen2.5-7B-Instruct-AWQ` (via vLLM, greedy decoding, seed 42) to write the text fields and the semantic lists, following the guardrails (no outside knowledge, keep qualifiers, leave unsupported fields empty) with three template examples. Output is strict JSON and is merged with the rule-based facts.
* **`vision_stage.py`** asks `Qwen/Qwen2.5-VL-7B-Instruct-AWQ` to transcribe only what is printed on the pack (claims, text, ingredient list, directions, storage, variant, packaging) for products with no description. If a photo conflicts with the record, the record wins.
* **Related products:** for products with no description, the text model also sees catalogue products from `unlabelled_data.csv` with the **same brand**, a very similar name, and **no product-type word in the part of the name that differs** (so *Baby Oil* never borrows from *Baby Powder*). It may only reuse facts that hold for the whole range.
* **`combine.py`**: products with a description take everything from the plain run. Products without one take descriptions, ingredients, storage and specifications from the rich run, and variants and nutrition from the plain run. These choices were made **field by field on the local validation set** (section 3).

## 2. How to run

**Hardware / limits:** one NVIDIA GPU with 16 GB+ (tested on a Kaggle T4). The submitted v3 run took 83.0 min (limit 180 min), with peak GPU memory under 16 GB (limit 24 GB). No paid services or APIs are used. Against the US$20 inference-cost cap: the run needs about 1.5 GPU-hours on a T4.

**Data:** put the challenge files in one folder (`Test_Masked.csv`, `template_input.csv`, `template.csv`, `unlabelled_data.csv`, `image_mapping.xlsx`) and extract the product images needed for test/template products:

```bash
pip install -r requirements.txt
export DISCHEM_DATA=/path/to/challenge/data
python src/extract_images.py /path/to/product_images.zip     # -> $DISCHEM_DATA/needed_images/images/*.jpg
```

**Option A: script**
```bash
./run_pipeline.sh /path/to/challenge/data /path/to/challenge/data/needed_images submission.csv
```

**Option B: Kaggle notebook:** upload the data files, the `src/*.py` files and the images zip as one private dataset, then run `notebooks/run_pipeline_kaggle.ipynb` with *GPU T4* and *Internet On* (models download from Hugging Face). Run the cells in order; the last cell prints the total time and validates the file.

The v4 variant is the same pipeline with `--fewshot fixed --style source` (plain run) and `--fewshot matched --style source` (rich run).

## 3. Local validation

The public leaderboard scores ~350 products, and differences under ~0.01 are noise. Instead of tuning on it, I built a local validation set:

* **`validation/make_valset.py`** samples 242 catalogue products from `unlabelled_data.csv` with the test set's category mix and photo coverage (72% vs 70%), excludes names that appear twice (the test set has none), then **masks them like the test set**: 43% blank descriptions (test: 41%), spec tables kept for 15% and ~47% of their cells masked, nutrition values partly masked, `do_not_predict_fields` copied per category.
* The validation records are **excluded** from sibling search and classifier training, so there's no leakage.
* **`validation/evaluate.py`** scores per field (item-level F1 with fuzzy matching for structured fields, content-word F1 for text), split by *has description / no description*.

**Ablation: which parts help?** (`validation/results/ablation_results.csv`; the v3 row is from `exp_7b_vs_14b.csv`, 7B gold. Gold = pipeline on the unmasked records)

| Variant | Overall | No-description products |
|---|---|---|
| Rules only | 0.430 | 0.242 |
| A: text model | 0.705 | 0.443 |
| A + post-processing | 0.691 | 0.437 |
| B: + related products | 0.711 | 0.455 |
| C: + photos (all fields) | 0.666 | 0.460 |
| D: + photos + related (all fields) | 0.668 | 0.465 |
| **v3: field-wise combination of A and D** | **0.719** | **0.473** |

Findings:
* Post-processing (classifier packaging, removing "guesses") hurt: a classifier guess counts as a false positive when the reference has no packaging value.
* Photos help descriptions, ingredients and storage for products without text, but hurt nutrition badly (0.65 → 0.22: values misread from photos) and add noise to variants. Using them only where they help gave the best score.
* Paired bootstrap over the 242 products (`validation/bootstrap.py`, `results/bootstrap_v3.csv`): v3 vs A +0.013 (95% interval +0.007 to +0.020, positive in 100% of resamples); v3 vs B +0.007 (0.000 to +0.015, positive in 97%).

Three of these changes were also submitted, and the leaderboard moved the same way each time, though every gap was within noise: post-processing (0.6040 vs 0.6057 without it), photos for all fields (v2, 0.5983) and the v3 combination (0.6075).

**A pitfall:** when the gold answers are written by a model, the scorer rewards agreement with *that* model. Comparing Qwen 7B against 14B (`exp_7b_vs_14b.csv`), each scored ~0.72 against its own gold and ~0.57 against the other's. Model comparisons were therefore made against model-free references: the original catalogue descriptions for text, and rules-only extraction for structured fields. On those, 14B was no better than 7B (short description 0.488 vs 0.585) and was about twice as slow, so 7B was kept.

**Prompt experiments** (`exp_examples_wording.csv`, model-free scoring): examples matched to the product type improved text for products without descriptions (+0.04 short, +0.02 long) but lowered structured fields (0.342 → 0.322). A "reuse the record's wording" rule improved text slightly (short 0.585 → 0.589, long 0.554 → 0.564) with a small drop on structured fields (0.342 → 0.337). The best mix (v4) scored within noise of v3 on the leaderboard.

## 4. Rules compliance

* Only the supplied datasets are used (`Test_Masked.csv`, templates, `unlabelled_data.csv`, `image_mapping.xlsx`, product images). There is no external data or web access at inference, apart from downloading the open model weights.
* Python only. The open-source packages are listed in `requirements.txt`, and there is no AutoML.
* The models are open-weight and openly available on Hugging Face (`Qwen/Qwen2.5-7B-Instruct-AWQ`, `Qwen/Qwen2.5-VL-7B-Instruct-AWQ`). There are no paid services.
* Reproducibility comes from greedy decoding and fixed seeds (42). Batched GPU inference can still introduce very small floating-point differences between runs.
* At most one retry per failed model call (invalid JSON), included in the timing.

## 5. Repository layout

```
src/            baseline.py, vision_stage.py, llm_stage.py, combine.py, extract_images.py
notebooks/      run_pipeline_kaggle.ipynb (submission), validation + experiment notebooks
validation/     make_valset.py, evaluate.py, bootstrap.py, postprocess.py (rejected experiment), results/*.csv
run_pipeline.sh end-to-end inference script
```

Competition data is **not** included (see `.gitignore`). Zindi rules forbid sharing it.
