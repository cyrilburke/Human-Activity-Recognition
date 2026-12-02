"""Orientation changes for HAR windows in physical units, before normalization."""
import torch

from src.dataset import NUM_CHANNELS, WINDOW_SIZE


def rotate_yz_window(x: torch.Tensor, quarter_turns: int) -> torch.Tensor:
    """Rotate all three sensor vectors around x by 0, 90, 180, or 270 degrees.

    One rotation is applied to every timestep. Swaps include the necessary sign
    changes so these are proper rotations, not reflections of the coordinate frame.
    """
    if x.shape != (WINDOW_SIZE, NUM_CHANNELS):
        raise ValueError("Expected one window with shape (128, 9)")
    if quarter_turns not in (0, 1, 2, 3):
        raise ValueError("quarter_turns must be 0, 1, 2, or 3")
    # Channel order: total_acc xyz, body_acc xyz, body_gyro xyz.
    vectors = x.reshape(WINDOW_SIZE, 3, 3)
    rotated = vectors.clone()
    if quarter_turns == 1:
        rotated[..., 1] = -vectors[..., 2]
        rotated[..., 2] = vectors[..., 1]
    elif quarter_turns == 2:
        rotated[..., 1:] = -vectors[..., 1:]
    elif quarter_turns == 3:
        rotated[..., 1] = vectors[..., 2]
        rotated[..., 2] = -vectors[..., 1]
    return rotated.reshape_as(x)


class RandomYZRotation:
    """Keep x fixed; randomly rotate y/z in a fraction of training windows.

    Conditional on augmentation, each nonidentity rotation has probability 1/3.
    Sampling uses PyTorch's RNG, seeded by training and by DataLoader workers.
    """

    def __init__(self, probability=0.5):
        if not 0 <= probability <= 1:
            raise ValueError("rotation probability must be between 0 and 1")
        self.probability = probability

    def __call__(self, x):
        if self.probability == 0:
            return x
        if self.probability < 1 and torch.rand(()).item() >= self.probability:
            return x
        turns = int(torch.randint(1, 4, ()).item())
        return rotate_yz_window(x, turns)


def resolve_augmentation(config=None):
    """Validate and fill defaults so saved configs describe the actual transform."""
    if config is None:
        config = {}
    if not isinstance(config, dict) or set(config) - {"rotation"}:
        raise ValueError("augmentation supports only a rotation section")
    rotation = config.get("rotation", {})
    if not isinstance(rotation, dict) or set(rotation) - {"enabled", "probability"}:
        raise ValueError("augmentation.rotation supports only enabled and probability")
    enabled = rotation.get("enabled", False)
    probability = rotation.get("probability", 0.5)
    if not isinstance(enabled, bool):
        raise ValueError("augmentation.rotation.enabled must be true or false")
    if isinstance(probability, bool) or not isinstance(probability, (int, float)):
        raise ValueError("augmentation.rotation.probability must be a number")
    RandomYZRotation(probability)  # Validate even when disabled; catch config typos early.
    return {"rotation": {"enabled": enabled, "probability": float(probability)}}
