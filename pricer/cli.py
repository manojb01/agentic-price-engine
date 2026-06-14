"""Command-line interface for the pricer package.

Subcommands:
    price             Estimate the price of a product description.
    build-vectorstore Build the product vector store from a HuggingFace dataset.
    scan              Scan deal feeds and print the selected deals.
    hunt              Run one full scan -> price -> notify cycle.
    reset-memory      Trim the deal memory file to its 2 most recent entries.
    evaluate          Benchmark an estimator against a HuggingFace dataset.
"""

import argparse
import sys

from dotenv import load_dotenv

from pricer.logging_setup import configure_logging


def cmd_price(args: argparse.Namespace) -> None:
    from pricer.pricing.ensemble import EnsembleEstimator
    from pricer.vectorstore.build import get_collection

    collection = get_collection()
    estimator = EnsembleEstimator(collection)
    estimate = estimator.price(args.description)
    print(f"${estimate:,.2f}")


def cmd_build_vectorstore(args: argparse.Namespace) -> None:
    from pricer.catalog.items import Item
    from pricer.vectorstore.build import build

    train, val, test = Item.from_hub(args.dataset)
    items = train + val + test if args.split == "all" else {"train": train, "validation": val, "test": test}[args.split]
    build(items)
    print(f"Built vector store from {len(items)} items ({args.split} split of {args.dataset}).")


def cmd_scan(args: argparse.Namespace) -> None:
    from pricer.deals.scanner import Scanner

    scanner = Scanner()
    selection = scanner.test_scan() if args.test else scanner.scan()
    if not selection:
        print("No deals found.")
        return
    for deal in selection.deals:
        print(f"${deal.price:,.2f}  {deal.product_description[:80]}")
        print(f"  {deal.url}")


def cmd_hunt(args: argparse.Namespace) -> None:
    from pricer.deals.memory import DealHunter

    hunter = DealHunter()
    memory = hunter.run()
    print(f"Memory now has {len(memory)} opportunit{'y' if len(memory) == 1 else 'ies'}.")


def cmd_reset_memory(args: argparse.Namespace) -> None:
    from pricer.deals.memory import DealHunter

    DealHunter.reset_memory()
    print("Memory file trimmed to its 2 most recent entries.")


def cmd_evaluate(args: argparse.Namespace) -> None:
    from pricer.catalog.items import Item
    from pricer.evaluation.benchmarks import evaluate

    _, _, test = Item.from_hub(args.dataset)

    if args.estimator == "ensemble":
        from pricer.pricing.ensemble import EnsembleEstimator
        from pricer.vectorstore.build import get_collection

        estimator = EnsembleEstimator(get_collection())
        function = estimator.price
    elif args.estimator == "retrieval":
        from pricer.pricing.retrieval import RetrievalEstimator
        from pricer.vectorstore.build import get_collection

        estimator = RetrievalEstimator(get_collection())
        function = estimator.price
    elif args.estimator == "neural":
        from pricer.pricing.neural import NeuralNetworkEstimator

        estimator = NeuralNetworkEstimator()
        function = estimator.price
    elif args.estimator == "finetuned":
        from pricer.pricing.finetuned import FineTunedEstimator

        estimator = FineTunedEstimator()
        function = estimator.price
    else:
        raise ValueError(f"Unknown estimator: {args.estimator}")

    function = lambda item, _f=function: _f(item.summary)
    evaluate(function, test, size=args.size)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pricer", description="LLM-based product price estimation and deal hunting.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    price_parser = subparsers.add_parser("price", help="Estimate the price of a product description.")
    price_parser.add_argument("description", help="Free-text product description.")
    price_parser.set_defaults(func=cmd_price)

    build_parser_ = subparsers.add_parser("build-vectorstore", help="Build the product vector store from a HuggingFace dataset.")
    build_parser_.add_argument("dataset", help="HuggingFace dataset name, e.g. 'manojreddybethi/pricer-data'.")
    build_parser_.add_argument("--split", choices=["train", "validation", "test", "all"], default="train")
    build_parser_.set_defaults(func=cmd_build_vectorstore)

    scan_parser = subparsers.add_parser("scan", help="Scan deal feeds and print the selected deals.")
    scan_parser.add_argument("--test", action="store_true", help="Use a fixed offline fixture instead of live feeds.")
    scan_parser.set_defaults(func=cmd_scan)

    hunt_parser = subparsers.add_parser("hunt", help="Run one full scan -> price -> notify cycle.")
    hunt_parser.set_defaults(func=cmd_hunt)

    reset_parser = subparsers.add_parser("reset-memory", help="Trim the deal memory file to its 2 most recent entries.")
    reset_parser.set_defaults(func=cmd_reset_memory)

    eval_parser = subparsers.add_parser("evaluate", help="Benchmark an estimator against a HuggingFace dataset.")
    eval_parser.add_argument("dataset", help="HuggingFace dataset name.")
    eval_parser.add_argument("--estimator", choices=["ensemble", "retrieval", "neural", "finetuned"], default="ensemble")
    eval_parser.add_argument("--size", type=int, default=200)
    eval_parser.set_defaults(func=cmd_evaluate)

    return parser


def main(argv=None) -> None:
    load_dotenv()
    configure_logging()
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
