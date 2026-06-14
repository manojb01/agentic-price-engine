"""Fine-tuned Llama-3.2-3B price estimator, served remotely via Modal."""

import modal

from pricer.config import MODAL_APP_NAME, MODAL_CLASS_NAME
from pricer.logging_setup import Component, RED


class FineTunedEstimator(Component):
    """Calls the fine-tuned model deployed on Modal to price a description."""

    name = "Fine-Tuned Estimator"
    color = RED

    def __init__(self, app_name: str = MODAL_APP_NAME, class_name: str = MODAL_CLASS_NAME):
        self.log("Fine-Tuned Estimator is initializing - connecting to Modal")
        pricer_cls = modal.Cls.from_name(app_name, class_name)
        self.pricer = pricer_cls()

    def price(self, description: str) -> float:
        """Make a remote call to return the estimate of the price of this item."""
        self.log("Fine-Tuned Estimator is calling the remote fine-tuned model")
        result = self.pricer.price.remote(description)
        self.log(f"Fine-Tuned Estimator completed - predicting ${result:.2f}")
        return result
