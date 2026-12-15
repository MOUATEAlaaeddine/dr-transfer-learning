# RetinaLens

RetinaLens compares three ImageNet transfer-learning strategies for five-grade diabetic retinopathy and includes a small scratch CNN. It is an educational research project for Master ISI S3, FSSM, Université Cadi Ayyad.

## Dataset and frozen protocol

The assignment's example dataset was unavailable when the team prepared the project. The documented fallback is the [224 px APTOS 2019 derivative](https://www.kaggle.com/datasets/sovitrath/diabetic-retinopathy-224x224-2019-data), with the same five ICDR grades. Keep `colored_images` under `data/raw`, with labels in the original folders. The retained split has 3,072 cross-validation and 511 test images. Its hash is `d950ae078e65`. The completed project uses validation folds 0–2 of five preassigned folds. Five VGG19 runs retain published macro-F1 values only.

## Local setup

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-app.txt
export PYTHONPATH="$PWD/src:$PWD"
python -m pytest -q
```

This checkout was verified with `outputs/deploy-arm/bin/python` on macOS arm64. Use the original data and `outputs/<run-id>/best.pt` files for real inference. See [deploy/README.md](deploy/README.md) for the compact app.

```sh
# Training commands for a separate experiment checkout with its own outputs
python scripts/prepare_data.py
python -m drtl.run --model mobilenetv4 --strategy partial_finetuning --fold 0
python scripts/run_grid.py --folds 0 1 2

# Validate original artifact coverage without opening the held-out images
python scripts/final_evaluation.py --folds 0 1 2 --runs-dir outputs/validation-inputs \
  --reported-validation output/retinalens-report/vgg19_reported_validation.json --check-only

# Inspect existing predictions and use the app on localhost
python -m drtl.evaluate --results-dir outputs/validation-inputs --out-dir outputs/recomputed-evaluation
python app/app.py
```

The published clean benchmark used validation-selected checkpoints, averaged each model's fold 0–2 probabilities, and evaluated 511 frozen images. The existing artifacts are under `results/`. To reproduce in a separate checkout, use the same `final_evaluation.py` command with `--skip-robustness --batch-size 8` in place of `--check-only`. Build the revised paper from `paper/` using `tectonic retinalens-paper.tex` once its generated tables and figures are present.

## Handoff analyses and full app

Run from the project root after restoring the authorized dataset, the 15 selected checkpoints, and the saved frozen-test predictions. The scripts write to new directories under `results/handoff-2026-12-15/`. On a Mac with Apple Silicon, use:

```sh
python scripts/robustness_eval.py --device mps --batch-size 12
python scripts/gradcam_gallery.py --device mps
python scripts/test_statistics.py --resamples 2000 --timing-repetitions 30
python scripts/build_handoff_tables.py
python scripts/stage_demo.py output/retinalens-deploy-full --full --link-weights
```

Use `--device cpu` for portability. The full app includes live inference for five model families, the team ensemble, and aggregate comparison tabs. Five VGG19 fold scores retain report-only provenance. VGG19 partial fine-tuning requires its original checkpoint for live inference.

### Demo

Start a temporary Gradio share with `python deploy/share_demo.py output/retinalens-deploy-full outputs/share-session`. The launcher requires a password by default. For a link the professor can open directly, use a new session directory and add `--no-auth`. Anyone with that link can run the demo while the Mac stays awake and online. Press Ctrl-C in the launch terminal or send SIGINT to the launcher when the presentation ends. The link also expires automatically. [Sharing and launch details](deploy/README.md#temporary-gradio-share)

The public repository includes code, aggregate results, and LaTeX source. The authorized local project provides the checkpoints, per-image predictions, original histories and Grad-CAM assets for a full rebuild. The PDF and raw-image figures are retained in the local handoff. For full deployment close to the trained checkpoints, follow [the deployment guide](deploy/README.md).

| Clean frozen-test model | Macro F1 | Accuracy |
| --- | ---: | ---: |
| ViT-B/16 | 0.6793 | 83.56% |
| DenseNet-201 | 0.6788 | 84.15% |
| VGG19-BN | 0.6739 | 83.95% |
| MobileNetV4 | 0.5892 | 77.30% |
| Scratch CNN | 0.5264 | 72.02% |
| Team ensemble | 0.6686 | 83.95% |

Sources are `results/final_test.csv` and `results/final_test_team_ensemble.csv`. Training on different devices makes runtimes descriptive. Duplicate groups were separated, and patient identifiers were unavailable. Use the app with authorized imagery. It is an educational tool and does not provide a diagnosis. Dataset access and reuse follow the original source terms.

| Assignment requirement | Evidence |
| --- | --- |
| Dataset, preprocessing, and shared settings (pp. 1–3) | `data/splits/folds.csv`, `configs/default.yaml`, `src/drtl/transforms.py` |
| Transfer strategies and scratch baseline (pp. 1, 3) | `src/drtl/models.py`, `results/summary.csv` |
| Validation and held-out results, ROC and confusion (p. 3) | `results/`, `output/retinalens-report/figures/` |
| Learning curves (p. 3) | 13 existing histories with partial metric coverage |
| Grad-CAM interpretation (pp. 2–3) | `src/drtl/gradcam.py`, app and new paper |
| English paper and contributions (pp. 1–4) | `paper/retinalens-paper.tex` |

Data preparation, training and evaluation live in `src/drtl/`. Reproducible commands are in `scripts/`. Notebooks, the Gradio app and tests have separate directories. MOUATE ALAA EDDINE prepared the split and pipeline, trained DenseNet-201 and integrated the work. MASSOUANE ABDELATI trained VGG19-BN. GUENNA IKRAM trained ViT-B/16. IGHOUMRANE Youssef trained the MobileNetV4 and scratch lane and verified the demo.
