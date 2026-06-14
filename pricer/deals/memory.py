"""Persistent memory and orchestration for the deal-hunting pipeline.

Tracks previously surfaced :class:`~pricer.deals.models.Opportunity` objects
in a JSON file so repeat runs don't re-notify on the same deals, and provides
a t-SNE projection of the product vector store for visualization.
"""

import json
import os
from typing import List, Tuple

import numpy as np
from sklearn.manifold import TSNE

from pricer.config import MEMORY_FILE
from pricer.deals.models import Opportunity
from pricer.logging_setup import BLUE, Component, configure_logging
from pricer.vectorstore.build import get_collection

CATEGORIES = [
    "Appliances",
    "Automotive",
    "Cell_Phones_and_Accessories",
    "Electronics",
    "Musical_Instruments",
    "Office_Products",
    "Tools_and_Home_Improvement",
    "Toys_and_Games",
]
COLORS = ["red", "blue", "brown", "orange", "yellow", "green", "purple", "cyan"]


class DealHunter(Component):
    """Runs the deal-hunting pipeline end-to-end with persistent memory."""

    name = "Deal Hunter"
    color = BLUE

    def __init__(self):
        configure_logging()
        self.memory = self.read_memory()
        self.collection = get_collection()
        self.planner = None

    def init_planner_as_needed(self) -> None:
        """Lazily construct the planner (and its estimators) on first use."""
        if not self.planner:
            from pricer.deals.planner import Planner

            self.log("Initializing")
            self.planner = Planner(self.collection)
            self.log("Ready")

    @staticmethod
    def read_memory() -> List[Opportunity]:
        """Load previously surfaced opportunities from MEMORY_FILE, if any."""
        if os.path.exists(MEMORY_FILE):
            with open(MEMORY_FILE, "r") as file:
                data = json.load(file)
            return [Opportunity(**item) for item in data]
        return []

    def write_memory(self) -> None:
        """Persist the current opportunity list to MEMORY_FILE."""
        data = [opportunity.model_dump() for opportunity in self.memory]
        with open(MEMORY_FILE, "w") as file:
            json.dump(data, file, indent=2)

    @staticmethod
    def reset_memory() -> None:
        """Trim MEMORY_FILE to its 2 most recent entries, for testing."""
        data = []
        if os.path.exists(MEMORY_FILE):
            with open(MEMORY_FILE, "r") as file:
                data = json.load(file)
        truncated = data[:2]
        with open(MEMORY_FILE, "w") as file:
            json.dump(truncated, file, indent=2)

    def run(self) -> List[Opportunity]:
        """Run one scan -> price -> notify cycle and persist any new opportunity."""
        self.init_planner_as_needed()
        self.log("Kicking off a run")
        result = self.planner.plan(memory=self.memory)
        self.log(f"Run completed and returned: {result}")
        if result:
            self.memory.append(result)
            self.write_memory()
        return self.memory

    @staticmethod
    def get_plot_data(max_datapoints: int = 2000) -> Tuple[List[str], np.ndarray, List[str]]:
        """Project the product vector store into 3D via t-SNE for visualization.

        :return: (documents, reduced 3D vectors, per-point color by category)
        """
        collection = get_collection()
        result = collection.get(
            include=["embeddings", "documents", "metadatas"], limit=max_datapoints
        )
        vectors = np.array(result["embeddings"])
        documents = result["documents"]
        categories = [metadata["category"] for metadata in result["metadatas"]]
        colors = [COLORS[CATEGORIES.index(c)] for c in categories]
        tsne = TSNE(n_components=3, random_state=42, n_jobs=-1)
        reduced_vectors = tsne.fit_transform(vectors)
        return documents, reduced_vectors, colors


if __name__ == "__main__":
    DealHunter().run()
