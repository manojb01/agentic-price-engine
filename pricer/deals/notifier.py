"""Push notifications for surfaced deal opportunities, via Pushover."""

import os

import requests
from litellm import completion

from pricer.config import MESSAGING_MODEL
from pricer.deals.models import Opportunity
from pricer.logging_setup import Component, WHITE

PUSHOVER_URL = "https://api.pushover.net/1/messages.json"


class Notifier(Component):
    """Sends push notifications about deal opportunities via Pushover."""

    name = "Notifier"
    color = WHITE
    MODEL = MESSAGING_MODEL

    def __init__(self):
        self.log("Notifier is initializing")
        self.pushover_user = os.getenv("PUSHOVER_USER", "your-pushover-user-if-not-using-env")
        self.pushover_token = os.getenv("PUSHOVER_TOKEN", "your-pushover-token-if-not-using-env")
        self.log("Notifier has initialized Pushover")

    def push(self, text):
        """Send a push notification via the Pushover API."""
        self.log("Notifier is sending a push notification")
        payload = {
            "user": self.pushover_user,
            "token": self.pushover_token,
            "message": text,
            "sound": "cashregister",
        }
        requests.post(PUSHOVER_URL, data=payload)

    def alert(self, opportunity: Opportunity):
        """Send a plain-text alert about the given opportunity."""
        text = f"Deal Alert! Price=${opportunity.deal.price:.2f}, "
        text += f"Estimate=${opportunity.estimate:.2f}, "
        text += f"Discount=${opportunity.discount:.2f} :"
        text += opportunity.deal.product_description[:100] + "... "
        text += opportunity.deal.url
        self.push(text)
        self.log("Notifier has completed")

    def craft_message(self, description: str, deal_price: float, estimated_true_value: float) -> str:
        """Use an LLM to write an exciting 2-3 sentence summary of the deal."""
        user_prompt = "Please summarize this great deal in 2-3 sentences to be sent as an exciting push notification alerting the user about this deal.\n"
        user_prompt += f"Item Description: {description}\nOffered Price: {deal_price}\nEstimated true value: {estimated_true_value}"
        user_prompt += "\n\nRespond only with the 2-3 sentence message which will be used to alert & excite the user about this deal"
        response = completion(
            model=self.MODEL,
            messages=[
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content

    def notify(self, description: str, deal_price: float, estimated_true_value: float, url: str):
        """Craft and push an alert about the given deal."""
        self.log("Notifier is crafting the message")
        text = self.craft_message(description, deal_price, estimated_true_value)
        self.push(text[:200] + "... " + url)
        self.log("Notifier has completed")
