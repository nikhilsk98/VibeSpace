# Two-tower retrieval: results

Catalog: 13,666 movies · training examples: 1,193,697 · best epoch 9 of 13 (early_stopping, 81.9 s on cuda) · split hash `b2c72a1124a2b4da`

| Model | Split | Recall@50 | Recall@100 | NDCG@10 | Coverage@100 | Mean popularity pct (top-10) |
|---|---|---|---|---|---|---|
| two-tower | val | 0.3190 | 0.4515 | 0.1051 | 0.488 | 0.971 |
| popularity | val | 0.1568 | 0.2373 | 0.0518 | 0.062 | 0.999 |
| dna_similarity | val | 0.0104 | 0.0220 | 0.0015 | 0.526 | 0.432 |
| plot_similarity | val | 0.0088 | 0.0169 | 0.0016 | 0.444 | 0.452 |
| two-tower | test | 0.2877 | 0.4134 | 0.0944 | 0.507 | 0.968 |
| popularity | test | 0.1434 | 0.2223 | 0.0502 | 0.069 | 0.999 |
| dna_similarity | test | 0.0101 | 0.0218 | 0.0017 | 0.515 | 0.428 |
| plot_similarity | test | 0.0089 | 0.0163 | 0.0015 | 0.423 | 0.449 |

**Gate (validation):** Recall@100 0.4515 = 1.90 x popularity (pass, needs >= 1.2) and vs DNA similarity 0.0220 (pass).
**ONNX parity:** max |PyTorch - ONNX| = 1.79e-07 on 1,000 users.

## Training curve (early-stopping users)

| Epoch | Loss | Temperature | Val Recall@100 |
|---|---|---|---|
| 1 | 6.2448 | 0.0704 | 0.4015 |
| 2 | 5.9807 | 0.0692 | 0.4198 |
| 3 | 5.8989 | 0.0679 | 0.4323 |
| 4 | 5.8436 | 0.0663 | 0.4319 |
| 5 | 5.8039 | 0.0648 | 0.4396 |
| 6 | 5.7704 | 0.0635 | 0.4434 |
| 7 | 5.7423 | 0.0621 | 0.4530 |
| 8 | 5.7165 | 0.0604 | 0.4503 |
| 9 | 5.6944 | 0.0592 | 0.4588 |
| 10 | 5.6742 | 0.0582 | 0.4558 |
| 11 | 5.6533 | 0.0570 | 0.4513 |
| 12 | 5.6355 | 0.0556 | 0.4513 |
| 13 | 5.6195 | 0.0546 | 0.4584 |
