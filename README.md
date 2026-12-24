# Hallucination Detection via Internal Representations

This project explores whether the **internal representations of a frozen observer LLM** can be used to detect hallucinations in text summaries — without any fine-tuning. The core idea is drawn from recent interpretability research: when a transformer reads a hallucinated passage, its residual stream and attention patterns encode a detectable signal that a simple linear probe can pick up.

Based off this [paper](https://www.baseten.co/research/do-transformers-notice-their-own-mistakes/) by Baseten research, as well as [LookbackLens](https://arxiv.org/abs/2407.07071)


## Approach

1. **Dataset creation** — Source articles are drawn from [CNN/DailyMail](https://huggingface.co/datasets/cnn_dailymail) and [XSum](https://huggingface.co/datasets/xsum). For each dataset, half the summaries are left faithful while the other half are modified by GPT-5.2 to contain a single subtle hallucination (`create_hallucination_dataset.py`).

2. **Activation extraction** — Each `[ARTICLE] … [SUMMARY] …` pair is fed through a frozen observer model (e.g. Llama-3.1-8B) via [TransformerLens](https://github.com/neelnanda-io/TransformerLens). The residual-stream activation at the **final token** of every layer is recorded (`hallucination_probe.py`).

3. **Linear probing** — A logistic-regression probe is trained per layer with stratified 5-fold cross-validation and a grid search over L2 regularisation strengths. The best layer is selected by mean F1 score.

4. **Lookback Lens baseline** — An alternative feature set based on per-head *lookback ratios* (context vs. newly-generated attention mass) is also evaluated (`lookback_lens.py`). This currently isn't working as well, trying to figure out if something is wrong with the code since it was even tried with the original dataset.

## First Results

F1 scores by layer for two observer models across both datasets:

![F1 by layer for Llama-3.1-8B and Gemma-2-9B on CNN/DM and XSum](output/f1_by_layer.png)

These results are preliminary and **do not yet show a reliable hallucination signal**. F1 treats "faithful" as the positive class:

| F1 | CNN/DM | XSum |
|---|---|---|
| Residual-stream probes (most layers) | ~0.55–0.65 | ~0.65–0.77 |
| Always predict "faithful" | 0.67 | 0.67 |
| Logistic regression on summary length, punctuation and digit counts | 0.63 | 0.74 |

- **CNN/DM:** the probes do not beat always predicting "faithful".
- **XSum:** the scores are confounded by length. GPT-edited summaries average 160 characters vs. 125 for the originals, so the probe may be detecting length rather than hallucination.
- The best layer and regularisation strength are chosen on the same folds used for reporting, so scores are slightly optimistic.

Next steps: length-matched rewrites of the faithful summaries, nested cross-validation, and reporting AUROC against these baselines.

## Repository Structure

| File | Purpose |
|---|---|
| `config.py` | Centralised experiment configuration (model, device, hyperparameters) |
| `evaluate_summaries.py` | End-to-end pipeline: sample CNN/DM → generate LLaMA summaries → evaluate faithfulness with GPT-5.3 |
| `create_hallucination_dataset.py` | Inject subtle hallucinations into half of existing summaries via GPT-5.2 |
| `import_xsum_subset.py` | Sample and save an XSum subset |
| `hallucination_probe.py` | Residual-stream linear probe: extract activations → layer sweep → save best probe |
| `lookback_lens.py` | Lookback Lens baseline: attention-based lookback ratios → logistic regression |
| `requirements.txt` | Python dependencies |

## Quick Start

```bash
pip install -r requirements.txt

# Run the residual-stream probe (requires a CUDA GPU for practical runtimes)
python hallucination_probe.py

# Or with a different observer model
python hallucination_probe.py --model google/gemma-2-9b
```
