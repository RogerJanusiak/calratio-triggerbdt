import logging

import typer

from core.config import FetchConfig


def set_logging(verbosity: int) -> None:
    levels = (logging.WARNING, logging.INFO, logging.DEBUG)
    logging.basicConfig(level=levels[min(verbosity, 2)], format="%(message)s", force=True)


def select_input_format(config: FetchConfig, daod: bool) -> None:
    if daod:
        config.input_format = "daod"
    elif config.input_format == "daod":
        raise typer.BadParameter("This config selects DAOD. Pass --daod to use it.")
