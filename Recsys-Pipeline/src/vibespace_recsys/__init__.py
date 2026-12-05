"""VibeSpace recsys models: two-tower retrieval (Model 2) and LightGBM LambdaRank ranker (Model 3).

The light serving API (contract C3) lives in :mod:`vibespace_recsys.serving` and needs only numpy, pandas,
lightgbm and onnxruntime; everything else (training, tuning, registry) needs the full environment.
"""

__version__ = "1.0.0"
