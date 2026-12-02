| Run | Trainable parameters | Memory estimate | Peak GPU memory | Training time | Steps | Adapter size | Best validation loss |
|---|---|---|---|---|---|---|---|
| LoRA (16-bit base) | 18,087,936 (1.05%) | 4.35 GB | 3.76 GB | 4.8 min | 102 | 69.0 MB | 1.1985 (step 100) |
| QLoRA (4-bit NF4 base) | 18,087,936 (1.05%) | 2.04 GB | 1.60 GB | 5.9 min | 102 | 69.0 MB | 1.2368 (step 75) |
| QLoRA with Unsloth (4-bit base) | 18,087,936 (1.05%) | 2.04 GB | 5.16 GB | 3.2 min | 102 | 69.0 MB | 1.2416 (step 75) |
