import torch


class AdamATan2(torch.optim.AdamW):
    """Drop-in stand-in for the real adam-atan2 CUDA extension.

    The official package (https://pypi.org/project/adam-atan2/) ships a custom
    CUDA kernel implementing the atan2-stabilized Adam update from Everett et al.
    (2024) and has no prebuilt wheel -- it must compile against a matching
    torch/CUDA toolchain, which HF Jobs' runtime (non-devel) containers lack
    (no nvcc). For this scaled reproduction we substitute standard AdamW, which
    has the same constructor signature (lr, weight_decay, betas) and the same
    role (adaptive first/second moment optimizer); it is not expected to change
    the architecture-level comparison at this training scale. Documented as a
    deviation in the logbook.
    """
    pass
