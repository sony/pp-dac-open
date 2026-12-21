"""Discriminator components."""

from .base import BaseDiscriminator
from .collection import DiscriminatorCollection
from .multi_period_discriminator import MultiPeriodDiscriminator
from .multi_resolution_discriminator import MultiResolutionDiscriminator

__all__ = [
	"BaseDiscriminator",
	"DiscriminatorCollection",
	"MultiPeriodDiscriminator",
	"MultiResolutionDiscriminator",
]
