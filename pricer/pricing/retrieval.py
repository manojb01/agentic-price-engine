"""Retrieval-augmented price estimator (RAG over the product vector store)."""

import re
from typing import List, Dict
from openai import OpenAI
from sentence_transformers import SentenceTransformer

from pricer.config import EMBEDDING_MODEL_NAME, RETRIEVAL_MODEL
from pricer.logging_setup import Component, BLUE


class RetrievalEstimator(Component):
    """Estimates price by retrieving similar products and asking an LLM for context."""

    name = "Retrieval Estimator"
    color = BLUE

    MODEL = RETRIEVAL_MODEL

    def __init__(self, collection):
        """
        Set up this instance by connecting to OpenAI, the Chroma datastore,
        and the sentence-embedding model used for similarity search.
        """
        self.log("Initializing Retrieval Estimator")
        self.client = OpenAI()
        self.collection = collection
        self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.log("Retrieval Estimator is ready")

    def make_context(self, similars: List[str], prices: List[float]) -> str:
        """
        Create context that can be inserted into the prompt
        :param similars: similar products to the one being estimated
        :param prices: prices of the similar products
        :return: text to insert in the prompt that provides context
        """
        message = "To provide some context, here are some other items that might be similar to the item you need to estimate.\n\n"
        for similar, price in zip(similars, prices):
            message += f"Potentially related product:\n{similar}\nPrice is ${price:.2f}\n\n"
        return message

    def messages_for(
        self, description: str, similars: List[str], prices: List[float]
    ) -> List[Dict[str, str]]:
        """
        Create the message list to be included in a call to OpenAI
        with the system and user prompt
        """
        message = f"Estimate the price of this product. Respond with the price, no explanation\n\n{description}\n\n"
        message += self.make_context(similars, prices)
        return [{"role": "user", "content": message}]

    def find_similars(self, description: str):
        """
        Return a list of items similar to the given one by looking in the Chroma datastore
        """
        self.log(
            "Retrieval Estimator is performing a RAG search of the Chroma datastore to find 5 similar products"
        )
        vector = self.model.encode([description])
        results = self.collection.query(query_embeddings=vector.astype(float).tolist(), n_results=5)
        documents = results["documents"][0][:]
        prices = [m["price"] for m in results["metadatas"][0][:]]
        self.log("Retrieval Estimator has found similar products")
        return documents, prices

    def get_price(self, s) -> float:
        """
        A utility that plucks a floating point number out of a string
        """
        s = s.replace("$", "").replace(",", "")
        match = re.search(r"[-+]?\d*\.\d+|\d+", s)
        return float(match.group()) if match else 0.0

    def price(self, description: str) -> float:
        """
        Estimate the price of the described product by looking up 5 similar
        products and including them as context in the prompt to an LLM.
        """
        documents, prices = self.find_similars(description)
        self.log(
            f"Retrieval Estimator is about to call {self.MODEL} with context including 5 similar products"
        )
        response = self.client.chat.completions.create(
            model=self.MODEL,
            messages=self.messages_for(description, documents, prices),
            seed=42,
            reasoning_effort="none",
        )
        reply = response.choices[0].message.content
        result = self.get_price(reply)
        self.log(f"Retrieval Estimator completed - predicting ${result:.2f}")
        return result
