"""Central configuration for the pricer package.

Values default to the resources already deployed/trained for this project,
but every path or identifier can be overridden via environment variables so
the project can be relocated without code changes.
"""

import os
from pathlib import Path

# Repository root (the directory containing this `pricer` package)
ROOT_DIR = Path(__file__).resolve().parent.parent

# --- Vector store ------------------------------------------------------

VECTORSTORE_PATH = os.getenv("PRICER_VECTORSTORE_PATH", str(ROOT_DIR / "products_vectorstore"))
VECTORSTORE_COLLECTION = os.getenv("PRICER_VECTORSTORE_COLLECTION", "products")
EMBEDDING_MODEL_NAME = os.getenv("PRICER_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# --- Fine-tuned model (served on Modal) ---------------------------------

MODAL_APP_NAME = os.getenv("PRICER_MODAL_APP_NAME", "pricer-service")
MODAL_CLASS_NAME = os.getenv("PRICER_MODAL_CLASS_NAME", "Pricer")

# --- Residual deep neural network ---------------------------------------

NEURAL_NETWORK_WEIGHTS_PATH = os.getenv("PRICER_NEURAL_NETWORK_WEIGHTS_PATH", "")
NEURAL_NETWORK_INPUT_SIZE = int(os.getenv("PRICER_NEURAL_NETWORK_INPUT_SIZE", "5000"))
NEURAL_NETWORK_Y_MEAN = float(os.getenv("PRICER_NEURAL_NETWORK_Y_MEAN", "4.434937953948975"))
NEURAL_NETWORK_Y_STD = float(os.getenv("PRICER_NEURAL_NETWORK_Y_STD", "1.0328539609909058"))

# --- Ensemble weighting ---------------------------------------------------

ENSEMBLE_WEIGHTS = {
    "retrieval": float(os.getenv("PRICER_WEIGHT_RETRIEVAL", "0.8")),
    "fine_tuned": float(os.getenv("PRICER_WEIGHT_FINE_TUNED", "0.1")),
    "neural_network": float(os.getenv("PRICER_WEIGHT_NEURAL_NETWORK", "0.1")),
}

# --- Preprocessing (description rewriting) ------------------------------

PREPROCESSOR_MODEL = os.getenv("PRICER_PREPROCESSOR_MODEL", "ollama/llama3.2")

# --- Deal hunting ----------------------------------------------------------

DEAL_THRESHOLD = float(os.getenv("PRICER_DEAL_THRESHOLD", "50"))
MEMORY_FILE = os.getenv("PRICER_MEMORY_FILE", str(ROOT_DIR / "memory.json"))

RETRIEVAL_MODEL = os.getenv("PRICER_RETRIEVAL_MODEL", "gpt-5.1")
SCANNER_MODEL = os.getenv("PRICER_SCANNER_MODEL", "gpt-5-mini")
PLANNER_MODEL = os.getenv("PRICER_PLANNER_MODEL", "gpt-5.1")
MESSAGING_MODEL = os.getenv("PRICER_MESSAGING_MODEL", "gpt-4o-mini")
