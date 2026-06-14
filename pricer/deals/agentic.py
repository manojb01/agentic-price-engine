"""Autonomous deal planner: an LLM tool-calling loop over scan/estimate/notify."""

import json
from typing import Dict, List, Optional

from openai import OpenAI

from pricer.config import PLANNER_MODEL
from pricer.deals.models import Deal, Opportunity
from pricer.deals.notifier import Notifier
from pricer.deals.scanner import Scanner
from pricer.logging_setup import Component, GREEN
from pricer.pricing.ensemble import EnsembleEstimator


class AutonomousPlanner(Component):
    """Gives an LLM three tools (scan, estimate, notify) and lets it run the workflow."""

    name = "Autonomous Planner"
    color = GREEN
    MODEL = PLANNER_MODEL

    def __init__(self, collection):
        self.log("Autonomous Planner is initializing")
        self.scanner = Scanner()
        self.ensemble = EnsembleEstimator(collection)
        self.notifier = Notifier()
        self.openai = OpenAI()
        self.memory = None
        self.opportunity = None
        self.log("Autonomous Planner is ready")

    def scan_the_internet_for_bargains(self) -> str:
        """Tool: scan RSS feeds for bargains."""
        self.log("Autonomous Planner is calling the scanner")
        results = self.scanner.scan(memory=self.memory)
        return results.model_dump_json() if results else "No deals found"

    def estimate_true_value(self, description: str) -> str:
        """Tool: estimate the true value of an item via the ensemble estimator."""
        self.log("Autonomous Planner is estimating value via the ensemble estimator")
        estimate = self.ensemble.price(description)
        return f"The estimated true value of {description} is {estimate}"

    def notify_user_of_deal(
        self, description: str, deal_price: float, estimated_true_value: float, url: str
    ) -> Dict:
        """Tool: notify the user about the single best deal (idempotent)."""
        if self.opportunity:
            self.log("Autonomous Planner is trying to notify the user a 2nd time; ignoring")
        else:
            self.log("Autonomous Planner is notifying the user")
            self.notifier.notify(description, deal_price, estimated_true_value, url)
            deal = Deal(product_description=description, price=deal_price, url=url)
            discount = estimated_true_value - deal_price
            self.opportunity = Opportunity(
                deal=deal, estimate=estimated_true_value, discount=discount
            )
        return "Notification sent ok"

    scan_function = {
        "name": "scan_the_internet_for_bargains",
        "description": "Returns top bargains scraped from the internet along with the price each item is being offered for",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
    }

    estimate_function = {
        "name": "estimate_true_value",
        "description": "Given the description of an item, estimate how much it is actually worth",
        "parameters": {
            "type": "object",
            "properties": {
                "description": {
                    "type": "string",
                    "description": "The description of the item to be estimated",
                },
            },
            "required": ["description"],
            "additionalProperties": False,
        },
    }

    notify_function = {
        "name": "notify_user_of_deal",
        "description": "Send the user a push notification about the single most compelling deal; only call this one time",
        "parameters": {
            "type": "object",
            "properties": {
                "description": {
                    "type": "string",
                    "description": "The description of the item itself scraped from the internet",
                },
                "deal_price": {
                    "type": "number",
                    "description": "The price offered by this deal scraped from the internet",
                },
                "estimated_true_value": {
                    "type": "number",
                    "description": "The estimated actual value that this is worth",
                },
                "url": {
                    "type": "string",
                    "description": "The URL of this deal as scraped from the internet",
                },
            },
            "required": ["description", "deal_price", "estimated_true_value", "url"],
            "additionalProperties": False,
        },
    }

    def get_tools(self):
        """Return the JSON tool definitions for the chat-completions tool-calling loop."""
        return [
            {"type": "function", "function": self.scan_function},
            {"type": "function", "function": self.estimate_function},
            {"type": "function", "function": self.notify_function},
        ]

    def handle_tool_call(self, message):
        """Dispatch each requested tool call to the corresponding method."""
        mapping = {
            "scan_the_internet_for_bargains": self.scan_the_internet_for_bargains,
            "estimate_true_value": self.estimate_true_value,
            "notify_user_of_deal": self.notify_user_of_deal,
        }
        results = []
        for tool_call in message.tool_calls:
            tool_name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments)
            tool = mapping.get(tool_name)
            result = tool(**arguments) if tool else ""
            results.append({"role": "tool", "content": result, "tool_call_id": tool_call.id})
        return results

    system_message = "You find great deals on bargain products using your tools, and notify the user of the best bargain."
    user_message = """
    First, use your tool to scan the internet for bargain deals. Then for each deal, use your tool to estimate its true value.
    Then pick the single most compelling deal where the price is much lower than the estimated true value, and use your tool to notify the user.
    Then just reply OK to indicate success.
    """
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]

    def plan(self, memory: List[str] = []) -> Optional[Opportunity]:
        """
        Run the full workflow, letting the LLM drive tool calls to surface a deal.
        :param memory: opportunities already surfaced in past runs
        :return: an Opportunity if one was surfaced, otherwise None
        """
        self.log("Autonomous Planner is kicking off a run")
        self.memory = memory
        self.opportunity = None
        messages = self.messages[:]
        done = False
        while not done:
            response = self.openai.chat.completions.create(
                model=self.MODEL, messages=messages, tools=self.get_tools()
            )
            if response.choices[0].finish_reason == "tool_calls":
                message = response.choices[0].message
                results = self.handle_tool_call(message)
                messages.append(message)
                messages.extend(results)
            else:
                done = True
        reply = response.choices[0].message.content
        self.log(f"Autonomous Planner completed with: {reply}")
        return self.opportunity
