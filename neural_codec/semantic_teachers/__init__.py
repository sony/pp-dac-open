"""Semantic teacher feature extractors used by distillation losses."""

from .aria_amt_teacher import AriaAmtSemanticTeacher
# from .aria_audio_reference_wrapper import AriaAudioReferenceEncoderWrapper

__all__ = ["AriaAmtSemanticTeacher"]
