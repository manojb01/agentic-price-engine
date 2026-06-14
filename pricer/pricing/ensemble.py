"""Ensemble price estimator combining retrieval, fine-tuned, and neural estimators.

The default weighting is ``retrieval=0.8``, ``fine_tuned=0.1``,
``neural_network=0.1`` (see :data:`pricer.config.ENSEMBLE_WEIGHTS`). If the
Modal-hosted fine-tuned model or the local neural network weights are
unavailable, the ensemble degrades gracefully: it logs a warning, drops the
unavailable estimator, and renormalizes the remaining weights so the
combined price is still produced.
"""

from pricer.config import ENSEMBLE_WEIGHTS
from pricer.catalog.summarize import Preprocessor
from pricer.pricing.finetuned import FineTunedEstimator
from pricer.pricing.neural import NeuralNetworkEstimator
from pricer.pricing.retrieval import RetrievalEstimator
from pricer.logging_setup import Component, YELLOW


class EnsembleEstimator(Component):
    """Combines multiple price estimators into a single weighted estimate."""

    name = "Ensemble Estimator"
    color = YELLOW

    def __init__(self, collection):
        self.log("Initializing Ensemble Estimator")
        self.weights = dict(ENSEMBLE_WEIGHTS)
        self.retrieval = RetrievalEstimator(collection)
        self.preprocessor = Preprocessor()

        self.fine_tuned = self._try_init("fine_tuned", FineTunedEstimator)
        self.neural_network = self._try_init("neural_network", NeuralNetworkEstimator)

        self.log("Ensemble Estimator is ready")

    def _try_init(self, key, cls):
        try:
            return cls()
        except Exception as exc:
            self.log(f"{cls.__name__} unavailable ({exc}); dropping '{key}' from the ensemble")
            self.weights.pop(key, None)
            return None

    def _normalized_weights(self):
        total = sum(self.weights.values())
        if total <= 0:
            return {"retrieval": 1.0}
        return {k: v / total for k, v in self.weights.items()}

    def price(self, description: str) -> float:
        """
        Run the ensemble: rewrite the description, ask each available estimator
        for a price, and return the weighted combination.
        """
        self.log("Running Ensemble Estimator - preprocessing text")
        rewrite = self.preprocessor.preprocess(description)
        self.log(f"Pre-processed text using {self.preprocessor.model_name}")

        estimates = {"retrieval": self.retrieval.price(rewrite)}

        if self.fine_tuned is not None:
            try:
                estimates["fine_tuned"] = self.fine_tuned.price(rewrite)
            except Exception as exc:
                self.log(f"Fine-tuned estimator failed at inference time ({exc}); dropping it")
                self.weights.pop("fine_tuned", None)

        if self.neural_network is not None:
            try:
                estimates["neural_network"] = self.neural_network.price(rewrite)
            except Exception as exc:
                self.log(f"Neural network estimator failed at inference time ({exc}); dropping it")
                self.weights.pop("neural_network", None)

        weights = self._normalized_weights()
        combined = sum(estimates[k] * weights.get(k, 0.0) for k in estimates)
        self.log(f"Ensemble Estimator complete - returning ${combined:.2f}")
        return combined
