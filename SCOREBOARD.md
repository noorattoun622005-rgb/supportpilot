# Scoreboard

Same 30 test questions (`tests/test_questions.csv`, 6 should be refused) and the same rules for every row: greedy decoding (temperature 0), at most 128 new tokens; exact match for the 12 short answers, the final grade of two human graders (1 / 0.5 / 0) for the 18 longer answers. Refusal accuracy = share of the 6 should-refuse cases declined. Peak GPU memory and training time on one Tesla T4. Phase 2 rows are copied exactly as reported in Phase 2 (tag `phase-2`).

| Phase | Model | Method | Accuracy | Refusal accuracy | Peak GPU memory | Training time |
|---|---|---|---|---|---|---|
| 2 | Small model (SmolLM2-135M), base | No training | 31.7% | 16.7% | — | — |
| 2 | Small model + continued pretraining | Full fine-tuning | 8.3% | 0.0% | not recorded | 27.9 min |
| 2 | Small model + continued pretraining + SFT | Full fine-tuning | 38.3% | 16.7% | not recorded | 1.7 min |
| 3 | Larger model (SmolLM2-1.7B-Instruct), zero-shot | No training | 25.0% | 66.7% | — | — |
| 3 | Larger model, 3-shot prompt | No training | 33.3% | 66.7% | — | — |
| 3 | Larger model + SFT | LoRA (16-bit base) | 43.3% | 33.3% | 3.76 GB | 4.8 min |
| 3 | Larger model + SFT | QLoRA (4-bit base) | 28.3% | 100.0% | 1.60 GB | 5.9 min |
| 3 | Larger model + SFT | QLoRA with Unsloth | 35.0% | 100.0% | 5.16 GB | 3.2 min |
| 3 | Best model, Q4_K_M GGUF on a laptop | Local deployment | 40.0% | 50.0% | — | — |

Laptop model: `supportpilot-Q4_K_M.gguf` (0.98 GB, Q4_K_M, from the lora adapter), 9.0 tokens/s via ollama on Windows 11, 12th Gen Intel(R) Core(TM) i7-12650H, 15.7 GB RAM.
