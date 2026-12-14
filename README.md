# SupportPilot — a customer-support assistant built on ABCD (AcmeCorp)

**Team:** Noor Attoun · Shahd Al-Omari · Faten Jadou · Yaqeen Ziad
**Course:** Building LLM Systems — Team Project · **Tags:** `phase-2`, `phase-3`
**Reports:** [Phase 2](report/Phase2_Report.pdf) · [Phase 3](report/Phase3_Report.pdf)

One product built over the course phases, always scored on the same 30 test questions
([`tests/test_questions.csv`](tests/test_questions.csv), 6 of them should be refused):

| Phase | What we built | Code |
|---|---|---|
| 2 | Trained **SmolLM2-135M** ourselves: continued pretraining on 2.7M tokens of ABCD text, then full SFT on 591 question–answer pairs | `train_cpt.py`, `train_sft.py` |
| 3 | Fine-tuned **SmolLM2-1.7B-Instruct** with **LoRA** (16-bit base) and **QLoRA** (4-bit base), repeated QLoRA with **Unsloth**, merged the best adapter, converted it to a **Q4_K_M GGUF** file and ran it on a laptop with **Ollama** | `train_lora.py`, `train_unsloth.py`, `merge_and_convert.py`, `Modelfile` |

All results: [`SCOREBOARD.md`](SCOREBOARD.md) (Phase 2 rows as reported in Phase 2, Phase 3 rows below them).

## Models (private repositories of our Hugging Face organization `supportpilot`)

| Model | Link |
|---|---|
| Phase 2 — continued pretraining | [`supportpilot/supportpilot-cpt`](https://huggingface.co/supportpilot/supportpilot-cpt) |
| Phase 2 — SFT | [`supportpilot/supportpilot-sft`](https://huggingface.co/supportpilot/supportpilot-sft) |
| Phase 3 — LoRA adapter | [`supportpilot/supportpilot-lora`](https://huggingface.co/supportpilot/supportpilot-lora) |
| Phase 3 — QLoRA adapter | [`supportpilot/supportpilot-qlora`](https://huggingface.co/supportpilot/supportpilot-qlora) |
| Phase 3 — QLoRA with Unsloth | [`supportpilot/supportpilot-unsloth`](https://huggingface.co/supportpilot/supportpilot-unsloth) |
| Phase 3 — laptop model (GGUF + Modelfile) | [`supportpilot/supportpilot-gguf`](https://huggingface.co/supportpilot/supportpilot-gguf) |

Every repository has a model card (base model, training data, settings, scores). No weights, GGUF files or tokens
are in Git; the only secret is `HF_TOKEN` (see [`.env.example`](.env.example)), kept in Kaggle secrets.

## Team and roles

**Phase 2**

| Member | Role | Contribution |
|---|---|---|
| Noor Attoun | Team lead, training, grader A, repository, report | Chose the model and settings, ran all training on Kaggle and uploaded both models to Hugging Face, graded the 54 long answers as grader A, organised the repository and wrote the report and decision log |
| Shahd Al-Omari | SFT data, grader B, error analysis | Built and reviewed the 591 SFT pairs and the overlap check, graded the 54 long answers as grader B, labelled the 19 wrong SFT answers |
| Faten Jadou | Corpus | Prepared the CPT corpus (cleaning, PII placeholders, document-level splits) |
| Yaqeen Ziad | Test set and results | Revised the 30 test questions from v1 to v2, built the scoreboard, tables and figures |

**Phase 3** (the work was divided between the four of us; each member owned a part of the code)

| Member | Contribution |
|---|---|
| Noor Attoun | LoRA and QLoRA training on Kaggle (`train_lora.py`), memory estimates and cost table, final notebook run and the 5-epoch comparison, Hugging Face uploads, laptop model in Ollama (test questions and policy check set), demo video |
| Shahd Al-Omari | Scoring code for all models, including the API mode for the laptop model (`score.py`), and the policy check set (`tools/eval_policy_dev.py`), error analysis and scoreboard, grader A |
| Faten Jadou | Unsloth run and comparison with QLoRA (`train_unsloth.py`), merge, check and GGUF conversion (`merge_and_convert.py`), model cards, demo video |
| Yaqeen Ziad | The 151 policy pairs, the 93-question check set and their overlap check (`tools/make_policy_sft.py`), Modelfile and template checks, significance test (`tools/significance.py`), README, grader B |

## Setup

```bash
pip install -r requirements.txt      # Python 3.10+; training needs one GPU (we used a free Kaggle T4)
```

All settings are in [`config.yaml`](config.yaml) (seed 42): Phase 2 at the top, Phase 3 under `phase3:`.

## Scoring (every phase, every model)

`score.py` sends every model the same 30 questions with greedy decoding (temperature 0) and at most 128 new tokens,
and saves one results file per model (question, expected answer, model answer, score, note).
**Short answers (12):** exact match on the first word or number. **Longer answers (18):** graded 1 / 0.5 / 0 by two
team members, each alone and without seeing which model wrote the answer; disagreements settled together; first-round
agreement reported. A grade is applied only when the model's answer is word for word the graded one.

## Phase 2 — the small model

```bash
python train_cpt.py --push      # continued pretraining, ~30 min on a T4   (--quick: 5% of the data, 30 steps)
python train_sft.py --push      # SFT on the 591 pairs, ~2 min             (--quick)
python score.py                 # base, cpt, sft on the 30 questions -> results/phase2/
python score.py --ask SP-07 SP-25   # the same questions answered by the three models, side by side
```

The ABCD conversations are downloaded from the official GitHub release; a sample of the cleaned corpus is in
`data/cpt/`. Whole pipeline with outputs: [`notebooks/phase2.ipynb`](notebooks/phase2.ipynb); scripts run on Kaggle:
[`notebooks/run_on_kaggle_output.ipynb`](notebooks/run_on_kaggle_output.ipynb). Grades, hand check of 60 SFT pairs,
overlap audit, error analysis and loss curves: [`results/phase2/`](results/phase2).

## Phase 3 — LoRA, QLoRA, Unsloth and the laptop model

**Model:** `HuggingFaceTB/SmolLM2-1.7B-Instruct`, with its own ChatML chat template (not the Phase 2 template).

**Data:** the 591 Phase 2 SFT pairs plus **151 return and refund policy pairs** written from `data/guidelines.json`
by [`tools/make_policy_sft.py`](tools/make_policy_sft.py) (`data/sft_policy.jsonl`): eligibility per membership level,
receipt / original-packaging rules, return and refund methods, the $50 default, refund totals, status labels,
multi-turn follow-ups and refusals. No test question, day count or dollar amount from the test set is reused, and every
question passes the TF-IDF similarity check against the test questions (highest 0.544,
`results/phase3/overlap_policy_pairs.csv`). The same script writes `data/policy_dev.jsonl`, a separate **93-question
policy check set** that is never trained on. All pairs are converted to the messages format (`src/chat.py`) with one
system prompt (in `config.yaml`) that is also used for scoring and in the `Modelfile`; split by paraphrase group
(663 / 79); loss on the assistant answer only.

**Two equivalent ways to run it on Kaggle** (*GPU T4 x2* — only the first T4 is used —, *Internet On*, secret
`HF_TOKEN`, ≈90 min):

* [`notebooks/phase3.ipynb`](notebooks/phase3.ipynb) — the whole of Phase 3 as explicit Python cells, with the outputs
  of our run (policy pairs, data and chat template, masking, memory estimates, LoRA and QLoRA training, cost table,
  scoring on the test questions and the policy check set, merge, GGUF, Unsloth).
* [`notebooks/run_phase3_kaggle.ipynb`](notebooks/run_phase3_kaggle.ipynb) — runs the scripts:

```bash
python train_lora.py --smoke && python train_lora.py --4bit --smoke   # 60-step smoke tests
python train_lora.py --push              # LoRA: fp16 base, r=16, alpha=32, dropout 0.05, all linear layers, lr 2e-4
python train_lora.py --4bit --push       # QLoRA: identical, only the base model is loaded in 4-bit NF4
python score.py --phase 3 --models zero-shot few-shot lora qlora
python merge_and_convert.py --run lora --push    # merge into fp16, check answers, F16 GGUF -> Q4_K_M, upload
python train_unsloth.py --push           # QLoRA with Unsloth: same model, data, rank, lr, batch, number of steps
python score.py --phase 3 --models unsloth
python tools/scoreboard.py               # SCOREBOARD.md, cost table, LoRA-vs-QLoRA and laptop-vs-16-bit lists
```

Each run writes `results/phase3/cost_<run>.json` with the **memory estimate made before training** (Chapter 2,
slides 44–45), trainable parameters, peak GPU memory (`torch.cuda.max_memory_allocated`, reset before loading the
model), wall-clock training time, adapter size on disk and the best validation loss; and a loss curve in
`results/phase3/figures/`. Each training runs in its own process so the peak memory belongs to that run.

### Running the model on a laptop (Windows, Ollama)

1. Install Ollama from <https://ollama.com/download>.
2. From [`supportpilot/supportpilot-gguf`](https://huggingface.co/supportpilot/supportpilot-gguf) download
   `supportpilot-Q4_K_M.gguf` and `Modelfile` into one folder (signed in to Hugging Face, the repository is private).
3. In that folder:
   ```
   ollama create supportpilot-model -f Modelfile
   ollama run supportpilot-model --verbose
   ```
   `--verbose` prints the speed (eval rate, tokens/s). The Modelfile uses ChatML, our system prompt, stop token
   `<|im_end|>` and temperature 0.
4. Score it through Ollama's OpenAI-compatible API (`http://localhost:11434/v1`), from this repository:
   ```
   pip install pandas pyyaml requests psutil openpyxl
   python score.py --phase 3 --models gguf --api ollama
   ```
   This writes `results/phase3/results_gguf.csv` and `summary_gguf.json` (speed and the laptop's processor and RAM).
   The policy check set through the same API: `python tools/eval_policy_dev.py --api ollama`.

### Hand grading and the scoreboard

```bash
python tools/phase3_grading.py make     # blind sheets for the two graders (identical answers graded once)
python tools/phase3_grading.py apply    # agreement + Cohen's kappa, disagreements to settle, human_grades.csv
python tools/scoreboard.py
python tools/significance.py            # paired bootstrap: is a difference larger than 30-question noise?
```

### Phase 3 results in short

| Model | Accuracy (30 test questions) | Refusal accuracy | Policy check set (93) | Peak GPU memory | Training time |
|---|---|---|---|---|---|
| zero-shot / 3-shot | 26.7% / 33.3% | 66.7% / 66.7% | 0.0% / 20.4% | — | — |
| **LoRA (16-bit base)** | **61.7%** | 66.7% | **89.2%** | 3.76 GB (estimate 4.35) | 6.5 min |
| QLoRA (4-bit base) | 48.3% | 83.3% | 73.1% | 1.60 GB (estimate 2.04) | 7.9 min |
| QLoRA with Unsloth | 55.0% | 83.3% | — | 5.16 GB | 4.1 min |
| LoRA as Q4_K_M GGUF on the laptop | 46.7% | 33.3% | 73.1% | 0.98 GB file, 11.9 tokens/s (API) | — |

The two graders agreed on 86 of 93 long answers (92.5%, Cohen's κ 0.875). LoRA's gains over the Phase 2 SFT model
(+23.3 points), 3-shot (+28.3) and zero-shot (+35.0) are larger than the noise of a 30-question test (95% bootstrap
intervals exclude zero). Full discussion: [Phase 3 report](report/Phase3_Report.pdf).

## Repository

```
README.md, SCOREBOARD.md, config.yaml, requirements.txt, .env.example, Modelfile
train_cpt.py, train_sft.py        Phase 2: continued pretraining, SFT of the small model
train_lora.py                     Phase 3: LoRA and QLoRA (--4bit)
train_unsloth.py                  Phase 3: QLoRA with Unsloth
merge_and_convert.py              Phase 3: merge the adapter, make the GGUF file
score.py                          scores any model (Phase 2 models, Phase 3 models, the laptop model through its API)
src/                              config, data preparation, chat templates (template.py: Phase 2, chat.py: Phase 3),
                                  model loading and generation, training helpers, LoRA helpers, scoring
tools/                            make_policy_sft.py, eval_policy_dev.py, phase3_grading.py, scoreboard.py, significance.py,
                                  unsloth_run.py; Phase 2: build_sft_pairs.py, handbook.py
notebooks/                        phase2.ipynb, run_on_kaggle*.ipynb (Phase 2), phase3.ipynb, run_phase3_kaggle.ipynb (Phase 3),
                                  hf_upload_to_org.ipynb, hf_check_from_hub.ipynb
data/                             guidelines.json, kb.json, policy_handbook.jsonl, sft_pairs.jsonl, sft_policy.jsonl,
                                  policy_dev.jsonl, cpt/ (corpus sample)
tests/test_questions.csv          the 30 test questions (unchanged since Phase 2)
results/phase2/                   Phase 2 results files, grades, error analysis, figures/ (loss curves)
results/phase3/                   cost files and cost table, one results file per model, grading/, figures/,
                                  merge check, GGUF info, LoRA-vs-QLoRA and laptop-vs-16-bit lists, error analysis
report/                           Phase2_Report.pdf, Phase3_Report.pdf
```
