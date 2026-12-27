"""Where each feed's raw files and results live."""

from pathlib import Path

FEEDS = ("synthetic", "real", "holdout")
_feed = "synthetic"


def use_feed(name: str) -> None:
    """Selects the feed that raw_dir() and out_dir() point to."""
    global _feed
    if name not in FEEDS:
        raise ValueError(f"unknown feed: {name}")
    _feed = name


def current_feed() -> str:
    return _feed


def raw_dir() -> Path:
    return Path("data/raw") / _feed


def out_dir() -> Path:
    return Path("data/out") / _feed
