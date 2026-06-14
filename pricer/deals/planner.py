"""Fixed-workflow deal planner: scan, price, and alert on the best discount."""

from typing import List, Optional

from pricer.config import DEAL_THRESHOLD
from pricer.deals.models import Deal, Opportunity
from pricer.deals.notifier import Notifier
from pricer.deals.scanner import Scanner
from pricer.logging_setup import Component, GREEN
from pricer.pricing.ensemble import EnsembleEstimator


class Planner(Component):
    """Runs scan -> price -> notify in a fixed sequence."""

    name = "Planner"
    color = GREEN
    DEAL_THRESHOLD = DEAL_THRESHOLD

    def __init__(self, collection):
        self.log("Planner is initializing")
        self.scanner = Scanner()
        self.ensemble = EnsembleEstimator(collection)
        self.notifier = Notifier()
        self.log("Planner is ready")

    def run(self, deal: Deal) -> Opportunity:
        """Price up a single deal and return the resulting opportunity."""
        self.log("Planner is pricing up a potential deal")
        estimate = self.ensemble.price(deal.product_description)
        discount = estimate - deal.price
        self.log(f"Planner has processed a deal with discount ${discount:.2f}")
        return Opportunity(deal=deal, estimate=estimate, discount=discount)

    def plan(self, memory: List[str] = []) -> Optional[Opportunity]:
        """
        Run the full workflow:
        1. Scan RSS feeds for deals
        2. Price each deal with the ensemble estimator
        3. Notify the user about the best deal, if its discount clears the threshold
        :param memory: opportunities already surfaced in past runs
        :return: the best Opportunity if it clears DEAL_THRESHOLD, otherwise None
        """
        self.log("Planner is kicking off a run")
        seen_urls = {opp.deal.url for opp in memory}
        selection = self.scanner.scan(memory=memory)
        if selection:
            opportunities = [self.run(deal) for deal in selection.deals[:5]]
            opportunities.sort(key=lambda opp: opp.discount, reverse=True)
            best = opportunities[0]
            self.log(f"Planner has identified the best deal has discount ${best.discount:.2f}")
            if best.discount > self.DEAL_THRESHOLD and best.deal.url not in seen_urls:
                self.notifier.alert(best)
            self.log("Planner has completed a run")
            return best if best.discount > self.DEAL_THRESHOLD and best.deal.url not in seen_urls else None
        return None
