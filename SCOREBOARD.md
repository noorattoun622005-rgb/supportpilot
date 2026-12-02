# Scoreboard

Same 30 test questions (`tests/test_questions.csv`, 6 should be refused) and the same rules for every row: greedy decoding (temperature 0), at most 128 new tokens; exact match for the 12 short answers, the final grade of two human graders (1 / 0.5 / 0) for the 18 longer answers. Refusal accuracy = share of the 6 should-refuse cases declined. Peak GPU memory and training time on one Tesla T4. Phase 2 rows are copied exactly as reported in Phase 2 (tag `phase-2`).

| Phase | Model | Method | Accuracy | Refusal accuracy | Peak GPU memory | Training time |
|---|---|---|---|---|---|---|
| 2 | Small model (SmolLM2-135M), base | No training | 31.7% | 16.7% | — | — |
| 2 | Small model + continued pretraining | Full fine-tuning | 8.3% | 0.0% | not recorded | 27.9 min |
| 2 | Small model + continued pretraining + SFT | Full fine-tuning | 38.3% | 16.7% | not recorded | 1.7 min |
| 3 | Larger model (SmolLM2-1.7B-Instruct), zero-shot | No training | 10.0%* | 0.0% | — | — |
| 3 | Larger model, 3-shot prompt | No training | 28.3%* | 50.0% | — | — |
| 3 | Larger model + SFT | LoRA (16-bit base) | 50.0%* | 50.0% | 3.76 GB | 4.8 min |
| 3 | Larger model + SFT | QLoRA (4-bit base) | 28.3%* | 83.3% | 1.60 GB | 5.9 min |
| 3 | Larger model + SFT | QLoRA with Unsloth | 31.7%* | 83.3% | 5.16 GB | 3.2 min |
| 3 | Best model, Q4_K_M GGUF on a laptop | Local deployment | 50.0%* | 83.3% | — | — |

\* provisional (keyword rubric) until hand-graded: zero-shot: 18 answers not hand-graded yet; few-shot: 18 answers not hand-graded yet; lora: 18 answers not hand-graded yet; qlora: 18 answers not hand-graded yet; unsloth: 18 answers not hand-graded yet; gguf: 18 answers not hand-graded yet

Laptop model: `supportpilot-Q4_K_M.gguf` (0.98 GB, Q4_K_M, from the lora adapter), 8.6 tokens/s via ollama on Windows 11, 12th Gen Intel(R) Core(TM) i7-12650H, 15.7 GB RAM.
