"""Colab helper: optional CatBoost training on a CUDA GPU.

Python imports this file at startup when its folder is on PYTHONPATH.
The Colab notebook adds this folder to PYTHONPATH. This file does nothing
unless the environment variable OPAQ_CATBOOST_GPU is "1".

When OPAQ_CATBOOST_GPU=1, every CatBoostClassifier / CatBoostRegressor
made by the project scripts trains on the GPU:
  * task_type = "GPU"
  * boosting_type = "Plain" (the CPU default for these losses), so the
    GPU does not switch to Ordered boosting on small data
  * thread_count is dropped (it is a CPU-only option)

The project scripts stay unchanged. Because PYTHONPATH is inherited, the
setting also reaches the worker processes that the scripts start.

CatBoost on GPU is not deterministic, so the numbers can differ a little
from the saved CPU results. The default in the notebook is CPU, which
reproduces the saved results. If a setting cannot run on GPU (for example
rsm), CatBoost raises its own error.
"""
import os

if os.environ.get("OPAQ_CATBOOST_GPU") == "1":
    try:
        import catboost
    except Exception:  # catboost is not installed: nothing to patch
        catboost = None

    if catboost is not None:

        def _gpu_default(cls):
            class GPUDefault(cls):
                def __init__(self, *args, **kwargs):
                    kwargs["task_type"] = "GPU"
                    kwargs.setdefault("boosting_type", "Plain")
                    kwargs.pop("thread_count", None)
                    super().__init__(*args, **kwargs)

            GPUDefault.__name__ = cls.__name__
            GPUDefault.__qualname__ = cls.__qualname__
            return GPUDefault

        catboost.CatBoostClassifier = _gpu_default(catboost.CatBoostClassifier)
        catboost.CatBoostRegressor = _gpu_default(catboost.CatBoostRegressor)
