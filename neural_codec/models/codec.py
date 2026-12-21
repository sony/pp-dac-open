"""Top-level neural codec composition model."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from neural_codec.decoders.base import BaseDecoder
from neural_codec.encoders.base import BaseEncoder
from neural_codec.quantizers.base import BaseQuantizer


class NeuralCodec(nn.Module):
    """Compose encoder, quantizer, and decoder into one forward path."""

    def __init__(
        self,
        encoder: BaseEncoder,
        quantizer: BaseQuantizer,
        decoder: BaseDecoder,
        auxiliary_heads: nn.ModuleDict | None = None,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.quantizer = quantizer
        self.decoder = decoder
        self.auxiliary_heads = auxiliary_heads or nn.ModuleDict()

    def forward(
        self,
        audio: torch.Tensor,
        lengths: torch.Tensor | None = None,
        *,
        compute_quantizer_losses: bool = True,
    ) -> dict[str, Any]:
        z, encoder_info = self.encoder(audio, lengths=lengths)
        z_q, codes, quantizer_losses, quantizer_info = self.quantizer(
            z,
            lengths=lengths,
            compute_losses=compute_quantizer_losses,
        )
        audio_hat, decoder_info = self.decoder(z_q)

        aux_outputs: dict[str, dict[str, Any]] = {}
        for name, head in self.auxiliary_heads.items():
            prediction, head_info = head(z, lengths=lengths)
            aux_outputs[name] = {
                "prediction": prediction,
                "info": head_info,
            }

        return {
            "audio_hat": audio_hat,
            "z": z,
            "z_q": z_q,
            "codes": codes,
            "aux_outputs": aux_outputs,
            "quantizer_losses": quantizer_losses,
            "info": {
                "encoder": encoder_info,
                "quantizer": quantizer_info,
                "decoder": decoder_info,
            },
        }

    def encode_audio(
        self, audio: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Encode waveform input to discrete token IDs."""
        z, encoder_info = self.encoder(audio, lengths=lengths)
        codes = self.quantizer.encode(z)
        info = {
            "encoder": encoder_info,
            "codes_shape": tuple(codes.shape),
        }
        return codes, info

    def decode_codes(
        self, codes: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Decode discrete token IDs into reconstructed audio."""
        z_q = self.quantizer.decode(codes)
        audio_hat, decoder_info = self.decoder(z_q, lengths=lengths)
        info = {
            "decoder": decoder_info,
            "z_q_shape": tuple(z_q.shape),
        }
        return audio_hat, info
