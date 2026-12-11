"""eloquence_eval: eloquence-weighted evaluation of post-treatment glioma segmentation.

The reusable metric layer (:mod:`eloquence_eval.metrics`, :mod:`eloquence_eval.stats`) depends only on
NumPy/SciPy/pandas. Everything that touches deep learning (``models``, ``training``, ``inference``)
imports PyTorch lazily, so the metrics can be used without a GPU stack.
"""

__version__ = "1.0.0"

#: Version of the metric definitions. Identical numerics to ``eloquence_metrics.py`` 0.4.0 shipped with
#: the v4 benchmark, so published results remain reproducible.
METRICS_VERSION = "0.4.0"

__all__ = ["__version__", "METRICS_VERSION"]
