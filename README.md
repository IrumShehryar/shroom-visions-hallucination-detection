# SHROOM-Visions Hallucination Detection Pipeline

This repo implements a detection pipeline for **[SHROOM-Visions 2026](https://helsinki-nlp.github.io/shroom/2026)** — the "Shared-task on Hallucinations and Related Observable Overgeneration Mistakes in vision language models," run by Helsinki NLP — targeting the English subset.

## What the task asks for

Given an image, a text prompt, and a vision-language model's generated response to that prompt, the goal is to find every **hallucinated span** in the response — text that isn't supported by the image — and for each one report:

- the character offsets of the span,
- which of five categories it falls into:
  - **Invention** — an entity, object, property, or event that isn't in the image at all
  - **Mischaracterization** — something in the image, but described incorrectly
  - **OCR** — text visible in the image, misread in the response
  - **Miscounting** — a wrong quantity for something visible
  - **Other** — a hallucination that doesn't fit the above
- a confidence/probability score for that flag.

Submissions are scored on character-level metrics comparing predicted spans/categories/probabilities against gold annotations. The organizers' dataset spans four languages (Chinese, English, French, Italian) with outputs from multiple vision-language models; this repo targets the English subset.

## Pipeline

```
image + prompt + response
        |
        v
  Haiku 4.5 (src/vision_llm.py, src/prompt_builder.py)
  zero-shot audit -> flagged spans + category + confidence
        |
        v
  Numeral relabeling (src/relabel_miscounting.py)
  short mischaracterization spans containing a numeral -> miscounting
        |
        v
  Sonnet 5 second-opinion verification, mischaracterization/miscounting only
  (src/verify_mischaracterization.py, src/verify_miscounting.py,
   src/verify_flag_with_sonnet.py) -> confirm/reject each flag
        |
        v
  Span mapping (src/span_mapper.py)
  maps reported span text back to character offsets in the response
        |
        v
  submission JSONL (src/generate_test_predictions.py, src/format_checker.py)
```

Haiku 4.5 does the initial zero-shot detection pass over every sample. Two cheap deterministic/LLM-assisted fixes are layered on top before spans are mapped to character offsets and validated against the official submission format: a numeral-based relabeling rule that catches a systematic mischaracterization/miscounting confusion, and a Sonnet 5 verification step that re-checks Haiku's mischaracterization and miscounting flags against the image before they're kept.

Both post-processing steps were validated on held-out labeled data before being deployed, and both produced a confirmed real gain on the leaderboard.

A detailed write-up of the system, validation methodology, and results — **IrumS at SHROOM-Visions 2026: When One Fix Doesn't Fit All — Category-Aware Hallucination Span Detection**, by Irum Shehryar — has been accepted at the UncertaiNLP workshop, co-located with EMNLP 2026. The system ranked 13th of 28 (Cor+Lbl 0.3015, Cor 0.3949, IoU 0.3421). A link to the published paper will be added here once the official proceedings are available.

## Repo scope

This repo tracks only the live pipeline files that produce a submission — not the research/validation trail (dev-set error analysis, ablations, chart generation, manual review tooling) used to arrive at it.

## Setup

Create a virtual environment and install the pipeline dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Download the NLTK tokenizer and tagger data used by span mapping:

```powershell
python -m nltk.downloader averaged_perceptron_tagger_eng punkt_tab
```

Set `ANTHROPIC_API_KEY` in a `.env` file at the repository root:

```text
ANTHROPIC_API_KEY=your_api_key_here
```

The organizers' dataset and images aren't included here. In `src/generate_test_predictions.py`, set `TEST_DATA_PATH` and `IMAGES_DIR` to your local copies.

## How to run

From the repo root:

```
python -m src.generate_test_predictions
```

This calls Haiku 4.5 once per sample in `TEST_DATA_PATH`, checkpointing raw responses to a local cache every 25 samples so a crash or interruption doesn't cost you re-calls — rerunning the command resumes from the cache instead of re-querying already-processed samples. Before spending any API calls, it prints how many samples remain and asks for `y`/`n` confirmation.

Once all samples are cached, it applies the numeral-relabeling fix, runs Sonnet 5 verification on mischaracterization/miscounting flags (toggle with `ENABLE_SONNET_VERIFICATION` / `ENABLE_MISCOUNTING_VERIFICATION` at the top of the file — each has its own cache, so disabling one doesn't affect the other's cached verdicts), maps spans to character offsets, writes the submission JSONL to `SUBMISSION_OUT`, and validates it with `format_checker.py` before reporting it ready to submit.
