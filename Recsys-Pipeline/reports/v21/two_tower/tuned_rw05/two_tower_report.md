# Two-tower retrieval: results

Catalog: 13,666 movies · training examples: 1,193,697 · best epoch 16 of 20 (early_stopping, 1074.9 s on cuda) · split hash `b2c72a1124a2b4da`

| Model | Split | Recall@50 | Recall@100 | NDCG@10 | Coverage@100 | Mean popularity pct (top-10) |
|---|---|---|---|---|---|---|
| two-tower | val | 0.3646 | 0.4985 | 0.1304 | 0.686 | 0.952 |
| popularity | val | 0.1568 | 0.2373 | 0.0518 | 0.062 | 0.999 |
| dna_similarity | val | 0.0104 | 0.0220 | 0.0015 | 0.526 | 0.432 |
| plot_similarity | val | 0.0088 | 0.0169 | 0.0016 | 0.444 | 0.452 |
| two-tower | test | 0.3201 | 0.4516 | 0.1120 | 0.701 | 0.948 |
| popularity | test | 0.1434 | 0.2223 | 0.0502 | 0.069 | 0.999 |
| dna_similarity | test | 0.0101 | 0.0218 | 0.0017 | 0.515 | 0.428 |
| plot_similarity | test | 0.0089 | 0.0163 | 0.0015 | 0.423 | 0.449 |

**Gate (validation):** Recall@100 0.4985 = 2.10 x popularity (pass, needs >= 1.2) and vs DNA similarity 0.0220 (pass).
**ONNX parity:** max |PyTorch - ONNX| = 2.38e-07 on 1,000 users.

## Training curve (early-stopping users)

| Epoch | Loss | Temperature | Val Recall@100 |
|---|---|---|---|
| 1 | 6.2259 | 0.0426 | 0.4390 |
| 2 | 5.7941 | 0.0422 | 0.4671 |
| 3 | 5.6926 | 0.0417 | 0.4778 |
| 4 | 5.6305 | 0.0412 | 0.4827 |
| 5 | 5.5804 | 0.0407 | 0.4890 |
| 6 | 5.5388 | 0.0402 | 0.4902 |
| 7 | 5.4992 | 0.0397 | 0.4978 |
| 8 | 5.4658 | 0.0392 | 0.4979 |
| 9 | 5.4340 | 0.0388 | 0.4939 |
| 10 | 5.4052 | 0.0382 | 0.4953 |
| 11 | 5.3790 | 0.0376 | 0.4965 |
| 12 | 5.3529 | 0.0371 | 0.5001 |
| 13 | 5.3300 | 0.0366 | 0.4986 |
| 14 | 5.3051 | 0.0360 | 0.5012 |
| 15 | 5.2819 | 0.0353 | 0.5016 |
| 16 | 5.2620 | 0.0348 | 0.5048 |
| 17 | 5.2408 | 0.0342 | 0.5018 |
| 18 | 5.2216 | 0.0337 | 0.5034 |
| 19 | 5.2021 | 0.0331 | 0.5029 |
| 20 | 5.1838 | 0.0326 | 0.5026 |
