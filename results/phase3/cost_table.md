| Run | Trainable parameters | Memory estimate | Peak GPU memory | Training time | Steps | Adapter size | Best validation loss |
|---|---|---|---|---|---|---|---|
| LoRA (16-bit base) | 18,087,936 (1.05%) | 4.35 GB | 3.76 GB | 6.5 min | 126 | 69.0 MB | 0.6897 (step 125) |
| QLoRA (4-bit NF4 base) | 18,087,936 (1.05%) | 2.04 GB | 1.60 GB | 7.9 min | 126 | 69.0 MB | 0.7157 (step 125) |
| QLoRA with Unsloth (4-bit base) | 18,087,936 (1.05%) | 2.04 GB | 5.16 GB | 4.1 min | 126 | 69.0 MB | 0.7165 (step 125) |
