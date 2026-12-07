# Two-tower retrieval: results

Catalog: 13,666 movies · training examples: 1,193,697 · best epoch 10 of 14 (early_stopping, 270.7 s on cuda) · split hash `b2c72a1124a2b4da`

| Model | Split | Recall@50 | Recall@100 | NDCG@10 | Coverage@100 | Mean popularity pct (top-10) |
|---|---|---|---|---|---|---|
| two-tower | val | 0.3600 | 0.4950 | 0.1268 | 0.612 | 0.960 |
| popularity | val | 0.1568 | 0.2373 | 0.0518 | 0.062 | 0.999 |
| dna_similarity | val | 0.0104 | 0.0220 | 0.0015 | 0.526 | 0.432 |
| plot_similarity | val | 0.0088 | 0.0169 | 0.0016 | 0.444 | 0.452 |
| two-tower | test | 0.3192 | 0.4495 | 0.1095 | 0.638 | 0.957 |
| popularity | test | 0.1434 | 0.2223 | 0.0502 | 0.069 | 0.999 |
| dna_similarity | test | 0.0101 | 0.0218 | 0.0017 | 0.515 | 0.428 |
| plot_similarity | test | 0.0089 | 0.0163 | 0.0015 | 0.423 | 0.449 |

**Gate (validation):** Recall@100 0.4950 = 2.09 x popularity (pass, needs >= 1.2) and vs DNA similarity 0.0220 (pass).
**ONNX parity:** max |PyTorch - ONNX| = 2.98e-07 on 1,000 users.

## Training curve (early-stopping users)

| Epoch | Loss | Temperature | Val Recall@100 |
|---|---|---|---|
| 1 | 6.1899 | 0.0667 | 0.4491 |
| 2 | 5.8105 | 0.0627 | 0.4668 |
| 3 | 5.7246 | 0.0591 | 0.4785 |
| 4 | 5.6700 | 0.0558 | 0.4811 |
| 5 | 5.6283 | 0.0531 | 0.4856 |
| 6 | 5.5945 | 0.0508 | 0.4932 |
| 7 | 5.5662 | 0.0489 | 0.4913 |
| 8 | 5.5404 | 0.0472 | 0.4897 |
| 9 | 5.5186 | 0.0456 | 0.4987 |
| 10 | 5.4968 | 0.0442 | 0.5017 |
| 11 | 5.4801 | 0.0430 | 0.4996 |
| 12 | 5.4625 | 0.0420 | 0.5013 |
| 13 | 5.4487 | 0.0409 | 0.5010 |
| 14 | 5.4334 | 0.0400 | 0.5011 |
