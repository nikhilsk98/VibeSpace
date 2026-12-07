# Two-tower retrieval: results

Catalog: 13,666 movies · training examples: 1,193,697 · best epoch 13 of 17 (early_stopping, 900.9 s on cuda) · split hash `b2c72a1124a2b4da`

| Model | Split | Recall@50 | Recall@100 | NDCG@10 | Coverage@100 | Mean popularity pct (top-10) |
|---|---|---|---|---|---|---|
| two-tower | val | 0.3732 | 0.5077 | 0.1358 | 0.703 | 0.953 |
| popularity | val | 0.1568 | 0.2373 | 0.0518 | 0.062 | 0.999 |
| dna_similarity | val | 0.0104 | 0.0220 | 0.0015 | 0.526 | 0.432 |
| plot_similarity | val | 0.0088 | 0.0169 | 0.0016 | 0.444 | 0.452 |
| two-tower | test | 0.3311 | 0.4620 | 0.1191 | 0.719 | 0.950 |
| popularity | test | 0.1434 | 0.2223 | 0.0502 | 0.069 | 0.999 |
| dna_similarity | test | 0.0101 | 0.0218 | 0.0017 | 0.515 | 0.428 |
| plot_similarity | test | 0.0089 | 0.0163 | 0.0015 | 0.423 | 0.449 |

**Gate (validation):** Recall@100 0.5077 = 2.14 x popularity (pass, needs >= 1.2) and vs DNA similarity 0.0220 (pass).
**ONNX parity:** max |PyTorch - ONNX| = 2.38e-07 on 1,000 users.

## Training curve (early-stopping users)

| Epoch | Loss | Temperature | Val Recall@100 |
|---|---|---|---|
| 1 | 6.2126 | 0.0426 | 0.4424 |
| 2 | 5.7571 | 0.0423 | 0.4758 |
| 3 | 5.6532 | 0.0421 | 0.4816 |
| 4 | 5.5887 | 0.0420 | 0.4911 |
| 5 | 5.5374 | 0.0417 | 0.4976 |
| 6 | 5.4956 | 0.0414 | 0.4979 |
| 7 | 5.4581 | 0.0409 | 0.4991 |
| 8 | 5.4255 | 0.0404 | 0.5071 |
| 9 | 5.3961 | 0.0398 | 0.5020 |
| 10 | 5.3686 | 0.0393 | 0.5115 |
| 11 | 5.3444 | 0.0386 | 0.5073 |
| 12 | 5.3210 | 0.0380 | 0.5110 |
| 13 | 5.2991 | 0.0375 | 0.5163 |
| 14 | 5.2786 | 0.0368 | 0.5130 |
| 15 | 5.2597 | 0.0361 | 0.5145 |
| 16 | 5.2409 | 0.0355 | 0.5150 |
| 17 | 5.2222 | 0.0350 | 0.5091 |
