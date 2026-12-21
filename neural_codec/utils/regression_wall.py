"""Grouped regression targets for Phase 9 Milestone F."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

GROUPED_TEST_TARGETS: dict[str, list[str]] = {
    "architecture_shape_contracts": [
        "tests/test_dac_style_residual_conv_encoder.py",
        "tests/test_dac_style_residual_conv_decoder.py",
        "tests/test_dac_style_residual_vq.py",
        "tests/test_dac_style_vector_quantizer.py",
        "tests/test_dac_style_full_codec.py",
        "tests/test_discriminator_shapes.py",
    ],
    "loss_contract_checks": [
        "tests/test_reconstruction_losses.py",
        "tests/test_adversarial_losses.py",
        "tests/test_auxiliary_head_build_and_loss_routing.py",
    ],
    "parity_checks": [
        "tests/regression/test_dac_behavioral_parity.py",
    ],
    "train_resume_checks": [
        "tests/test_train_profile_entrypoint.py",
        "tests/test_train_adversarial_entrypoint.py",
        "tests/integration/test_adversarial_stability_smoke.py",
    ],
    "export_roundtrip_checks": [
        "tests/test_evaluate_codec_script.py",
        "tests/integration/test_export_and_inference_roundtrip.py",
    ],
}


def iter_group_targets() -> list[tuple[str, list[str]]]:
    return [(group, list(targets)) for group, targets in GROUPED_TEST_TARGETS.items()]


def resolve_targets(targets: list[str]) -> list[Path]:
    return [PROJECT_ROOT / target for target in targets]
