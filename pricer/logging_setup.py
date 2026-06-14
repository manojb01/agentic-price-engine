"""Shared logging configuration and a small colored-log mixin.

Every estimator and deal-hunting component logs through ``Component.log``,
which prefixes messages with the component's name and a terminal color so
that interleaved output from multiple components stays easy to follow.
"""

import logging

# ANSI foreground colors
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
BLUE = "\033[34m"
MAGENTA = "\033[35m"
CYAN = "\033[36m"
WHITE = "\033[37m"

# ANSI background color
BG_BLACK = "\033[40m"

# Reset code to return to default styling
RESET = "\033[0m"


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logging with a simple timestamped format.

    Safe to call multiple times; only the first call has an effect.
    """
    logging.basicConfig(
        level=level,
        format="[%(asctime)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


class Component:
    """Base class providing colored, named logging for pipeline components."""

    name: str = ""
    color: str = WHITE

    def log(self, message: str) -> None:
        """Log an info message, prefixed with this component's name and color."""
        logging.info(f"{BG_BLACK}{self.color}[{self.name}] {message}{RESET}")


# Maps ANSI sequences used by Component.log to HTML color values for the Gradio UI.
_ANSI_TO_HTML = {
    BG_BLACK + RED:     "#dd0000",
    BG_BLACK + GREEN:   "#00dd00",
    BG_BLACK + YELLOW:  "#dddd00",
    BG_BLACK + BLUE:    "#0000ee",
    BG_BLACK + MAGENTA: "#aa00dd",
    BG_BLACK + CYAN:    "#00dddd",
    BG_BLACK + WHITE:   "#87CEEB",
}


def reformat(message: str) -> str:
    """Convert ANSI-colored log lines to HTML spans for display in Gradio."""
    for ansi, color in _ANSI_TO_HTML.items():
        message = message.replace(ansi, f'<span style="color: {color}">')
    return message.replace(RESET, "</span>")
