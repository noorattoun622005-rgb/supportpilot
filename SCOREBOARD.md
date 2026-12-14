# Scoreboard

Same 30 test questions (`tests/test_questions.csv`, 6 should be refused) and the same rules for every row: greedy decoding (temperature 0), at most 128 new tokens; exact match for the 12 short answers, the final grade of two human graders (1 / 0.5 / 0) for the 18 longer answers. Refusal accuracy = share of the 6 should-refuse cases declined. Peak GPU memory and training time on one Tesla T4. Phase 2 rows are copied exactly as reported in Phase 2 (tag `phase-2`).

| Phase | Model | Method | Accuracy | Refusal accuracy | Peak GPU memory | Training time |
|---|---|---|---|---|---|---|
| 2 | Small model (SmolLM2-135M), base | No training | 31.7% | 16.7% | — | — |
| 2 | Small model + continued pretraining | Full fine-tuning | 8.3% | 0.0% | not recorded | 27.9 min |
| 2 | Small model + continued pretraining + SFT | Full fine-tuning | 38.3% | 16.7% | not recorded | 1.7 min |
| 3 | Larger model (SmolLM2-1.7B-Instruct), zero-shot | No training | 26.7% | 66.7% | — | — |
| 3 | Larger model, 3-shot prompt | No training | 33.3% | 66.7% | — | — |
| 3 | Larger model + SFT | LoRA (16-bit base) | 61.7% | 66.7% | 3.76 GB | 6.5 min |
| 3 | Larger model + SFT | QLoRA (4-bit base) | 48.3% | 83.3% | 1.60 GB | 7.9 min |
| 3 | Larger model + SFT | QLoRA with Unsloth | 55.0% | 83.3% | 5.16 GB | 4.1 min |
| 3 | Best model, Q4_K_M GGUF on a laptop | Local deployment | 46.7% | 33.3% | — | — |

Laptop model: `supportpilot-Q4_K_M.gguf` (0.98 GB, Q4_K_M, from the lora adapter), 11.9 tokens/s via ollama on Windows 11, 12th Gen Intel(R) Core(TM) i7-12650H, 15.7 GB RAM.

**Policy check set** (93 questions with other wordings and numbers, never trained on; yes/no -> first word, number -> first number, refusal -> declines). Always answering "Yes" would score 58.1%.

| Model | All 93 | Yes/no (48) | Yes/no, multi-turn (36) | Numbers (5) | Refusals (4) |
|---|---|---|---|---|---|
| zero-shot | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| 3-shot prompt | 20.4% | 33.3% | 0.0% | 0.0% | 75.0% |
| LoRA | 89.2% | 95.8% | 91.7% | 20.0% | 75.0% |
| QLoRA | 73.1% | 70.8% | 80.6% | 60.0% | 50.0% |
| LoRA, Q4_K_M GGUF on the laptop | 73.1% | 72.9% | 83.3% | 0.0% | 75.0% |
