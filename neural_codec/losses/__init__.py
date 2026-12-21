"""Loss module package for neural codec training."""

from .adversarial import (
    HingeDiscriminatorLoss,
    HingeGeneratorLoss,
    LSGANDiscriminatorLoss,
    LSGANGeneratorLoss,
)
from .auxiliary import AuxiliaryHeadMelL1Loss
from .base import BaseLoss
from .builders import build_loss, build_loss_collection
from .collection import LossCollection
from .feature_matching import FeatureMatchingLoss
from .semantic_distill import SemanticDistillCosineLoss, SemanticDistillL2Loss
from .spectral import (
    MelSpectrogramLoss,
    MultiResolutionSTFTLoss,
    MultiScaleSTFTLoss,
    StereoLRMSMelSpectrogramLoss,
    StereoLRSumDiffMultiScaleSTFTLoss,
)
from .waveform import WaveformL1Loss, WaveformMSELoss

__all__ = [
    "BaseLoss",
    "AuxiliaryHeadMelL1Loss",
    "FeatureMatchingLoss",
    "SemanticDistillCosineLoss",
    "SemanticDistillL2Loss",
    "HingeDiscriminatorLoss",
    "HingeGeneratorLoss",
    "LSGANDiscriminatorLoss",
    "LSGANGeneratorLoss",
    "LossCollection",
    "MelSpectrogramLoss",
    "StereoLRMSMelSpectrogramLoss",
    "StereoLRSumDiffMultiScaleSTFTLoss",
    "MultiScaleSTFTLoss",
    "MultiResolutionSTFTLoss",
    "WaveformL1Loss",
    "WaveformMSELoss",
    "build_loss",
    "build_loss_collection",
]
