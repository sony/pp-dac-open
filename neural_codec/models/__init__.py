"""Model construction and registries."""

from .builders import (
	build_codec,
	build_decoder,
	build_discriminator,
	build_discriminator_collection,
	build_encoder,
	build_head,
	build_quantizer,
)
from .codec import NeuralCodec
from .registry import (
	DECODER_REGISTRY,
	DISCRIMINATOR_REGISTRY,
	ENCODER_REGISTRY,
	HEAD_REGISTRY,
	LOSS_REGISTRY,
	QUANTIZER_REGISTRY,
	register_decoder,
	register_discriminator,
	register_encoder,
	register_head,
	register_loss,
	register_quantizer,
)

__all__ = [
	"DECODER_REGISTRY",
	"DISCRIMINATOR_REGISTRY",
	"ENCODER_REGISTRY",
	"HEAD_REGISTRY",
	"LOSS_REGISTRY",
	"NeuralCodec",
	"QUANTIZER_REGISTRY",
	"build_codec",
	"build_decoder",
	"build_discriminator",
	"build_discriminator_collection",
	"build_encoder",
	"build_head",
	"build_quantizer",
	"register_decoder",
	"register_discriminator",
	"register_encoder",
	"register_head",
	"register_loss",
	"register_quantizer",
]
