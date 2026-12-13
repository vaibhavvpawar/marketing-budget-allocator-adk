"""Campaign agent package exporting root_agent for ADK CLI and evaluation."""

from . import agent as agent
from .agent import root_agent

__all__ = ["agent", "root_agent"]
