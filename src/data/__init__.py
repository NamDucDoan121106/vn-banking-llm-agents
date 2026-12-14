"""Data layer for the Vietnamese banking-stock research project.

Import submodules explicitly, e.g. ``from src.data.events import ...``.
Avoid eager imports here so optional dependencies of News/LLM providers do
not break unrelated imports such as Events or Fundamental tests.
"""

__all__ = ["prices", "fundamentals", "events", "news", "disclosures"]
