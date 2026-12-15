"""Standalone inference components for mask candidates. No training or data readers."""
from .fusion import Proposal, View, fuse
from .geometry import Candidate, decode, encode

__all__ = ["Candidate", "Proposal", "View", "decode", "encode", "fuse"]
