"""Semantic distillation losses using frozen teacher feature extractors."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from neural_codec.models.registry import register_loss
from neural_codec.semantic_teachers import AriaAmtSemanticTeacher

from .auxiliary import _get_head_prediction
from .base import BaseLoss


class _SemanticDistillBase(BaseLoss):
    def __init__(
        self,
        head_name: str,
        teacher_type: str = "aria_amt",
        teacher_params: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if not head_name:
            raise ValueError("head_name must be a non-empty string.")
        if teacher_type != "aria_amt":
            raise ValueError("Only teacher_type='aria_amt' is currently supported.")

        self.head_name = head_name
        self.teacher_type = teacher_type
        # Keep teacher external to the module state_dict contract. This ensures
        # post-training resume does not require teacher tensors in model ckpts.
        teacher = AriaAmtSemanticTeacher(**(teacher_params or {}))
        teacher.eval()
        teacher.requires_grad_(False)
        object.__setattr__(self, "_teacher", teacher)

    @property
    def teacher(self) -> AriaAmtSemanticTeacher:
        return self._teacher

    def _ensure_teacher_device(self, audio: torch.Tensor) -> None:
        teacher = self._teacher
        if getattr(teacher, "input_sample_rate", None) is None:
            return
        try:
            teacher_device = next(teacher.parameters()).device
        except StopIteration:
            teacher_device = audio.device
        if teacher_device != audio.device:
            teacher.to(device=audio.device)

    def _compute_teacher_target(self, audio: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
        # Guard the full teacher path to avoid autograd graph creation.
        self._ensure_teacher_device(audio)
        with torch.no_grad():
            return self._teacher(audio)

    def _compute_loss_and_logs(
        self,
        prediction: torch.Tensor,
        teacher_target: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        raise NotImplementedError

    def forward(
        self,
        outputs: dict[str, Any],
        batch: dict[str, Any],
        step_info: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del step_info
        prediction = _get_head_prediction(outputs=outputs, head_name=self.head_name)
        if prediction.ndim != 3:
            raise ValueError(
                "Semantic prediction must have shape [B, D, N]. "
                f"Got shape {tuple(prediction.shape)}"
            )

        audio = batch.get("audio")
        if not isinstance(audio, torch.Tensor):
            raise KeyError("batch must include tensor key 'audio' for semantic distillation.")

        teacher_target, teacher_info = self._compute_teacher_target(audio)
        if teacher_target.ndim != 3:
            raise ValueError(
                "Teacher output must have shape [B, D, N]. "
                f"Got shape {tuple(teacher_target.shape)}"
            )
        if teacher_target.shape[0] != prediction.shape[0]:
            raise ValueError(
                f"Batch mismatch prediction={prediction.shape[0]} teacher={teacher_target.shape[0]}"
            )

        if teacher_target.shape[1] != prediction.shape[1]:
            raise ValueError(
                "Semantic feature dim mismatch between student and teacher: "
                f"student={prediction.shape[1]} teacher={teacher_target.shape[1]}"
            )

        if teacher_target.shape[-1] != prediction.shape[-1]:
            teacher_target = F.interpolate(
                teacher_target,
                size=int(prediction.shape[-1]),
                mode="linear",
                align_corners=False,
            )

        loss, task_logs = self._compute_loss_and_logs(prediction, teacher_target)
        common_logs: dict[str, torch.Tensor] = {
            "semantic_teacher_frames": torch.tensor(
                float(teacher_target.shape[-1]), device=loss.device
            ),
            "semantic_student_frames": torch.tensor(
                float(prediction.shape[-1]), device=loss.device
            ),
        }

        return loss, {**task_logs, **common_logs}


@register_loss("semantic_distill_l2")
class SemanticDistillL2Loss(_SemanticDistillBase):
    """L2 feature regression from student semantic head to frozen teacher targets."""

    def __init__(
        self,
        head_name: str,
        teacher_type: str = "aria_amt",
        teacher_params: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            head_name=head_name,
            teacher_type=teacher_type,
            teacher_params=teacher_params,
        )

    def _compute_loss_and_logs(
        self,
        prediction: torch.Tensor,
        teacher_target: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        loss = F.mse_loss(prediction, teacher_target)
        return loss, {
            "semantic_distill_l2": loss.detach(),
        }


@register_loss("semantic_distill_cosine")
class SemanticDistillCosineLoss(_SemanticDistillBase):
    """Cosine feature alignment loss from student features to frozen teacher targets."""

    def __init__(
        self,
        head_name: str,
        teacher_type: str = "aria_amt",
        teacher_params: dict[str, Any] | None = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__(
            head_name=head_name,
            teacher_type=teacher_type,
            teacher_params=teacher_params,
        )
        if eps <= 0.0:
            raise ValueError("eps must be > 0.")
        self.eps = float(eps)

    def _compute_loss_and_logs(
        self,
        prediction: torch.Tensor,
        teacher_target: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        pred_flat = prediction.transpose(1, 2).reshape(-1, prediction.shape[1])
        teacher_flat = teacher_target.transpose(1, 2).reshape(-1, teacher_target.shape[1])

        cosine = F.cosine_similarity(pred_flat, teacher_flat, dim=-1, eps=self.eps)
        cosine_mean = cosine.mean()
        loss = 1.0 - cosine_mean
        return loss, {
            "semantic_distill_cosine": loss.detach(),
            "semantic_distill_cosine_similarity": cosine_mean.detach(),
        }
