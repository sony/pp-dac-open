"""Auxiliary head implementations and base interfaces."""

from .base import BaseHead
from .latent_mel import LatentMelHead
from .semantic_student_linear import SemanticStudentLinearHead

__all__ = [
    "BaseHead",
    "LatentMelHead",
    "SemanticStudentLinearHead",
]
