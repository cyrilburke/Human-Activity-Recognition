"""Orientation changes for HAR windows in physical units, before normalization."""
import math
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


def rotate_yz_degrees(x: torch.Tensor, degrees: float) -> torch.Tensor:
    """Apply one rotation around x to every timestep and sensor group."""
    if x.shape != (WINDOW_SIZE, NUM_CHANNELS):
        raise ValueError("Expected one window with shape (128, 9)")
    if not math.isfinite(degrees):
        raise ValueError("degrees must be finite")

    angle = math.radians(degrees)
    cosine = math.cos(angle)
    sine = math.sin(angle)

    # Shape: timesteps, sensor groups, axes.
    vectors = x.reshape(WINDOW_SIZE, 3, 3)
    rotated = vectors.clone()

    rotated[..., 1] = cosine * vectors[..., 1] - sine * vectors[..., 2]
    rotated[..., 2] = sine * vectors[..., 1] + cosine * vectors[..., 2]

    return rotated.reshape_as(x)


class RandomYZRotation:
    """Keep x fixed; apply quarter turns with optional angular jitter.

    Selected windows choose a base rotation of 90, 180, or 270 degrees
    with equal probability. One optional offset is applied consistently
    across the entire window and all sensor groups.
    """

    def __init__(self, probability=0.5, angle_jitter_degrees=0.0):
        if not 0 <= probability <= 1:
            raise ValueError("rotation probability must be between 0 and 1")

        if (
            isinstance(angle_jitter_degrees, bool)
            or not isinstance(angle_jitter_degrees, (int, float))
            or not math.isfinite(angle_jitter_degrees)
            or not 0 <= angle_jitter_degrees <= 45
        ):
            raise ValueError(
                "angle_jitter_degrees must be a finite number between 0 and 45"
            )

        self.probability = probability
        self.angle_jitter_degrees = float(angle_jitter_degrees)

    def __call__(self, x):
        if self.probability == 0:
            return x
        if self.probability < 1 and torch.rand(()).item() >= self.probability:
            return x

        turns = int(torch.randint(1, 4, ()).item())
        rotated = rotate_yz_window(x, turns)

        # Preserve the original behavior and random draws when jitter is off.
        if self.angle_jitter_degrees == 0:
            return rotated

        offset = (
            2.0 * torch.rand(()).item() - 1.0
        ) * self.angle_jitter_degrees

        return rotate_yz_degrees(rotated, offset)


class RandomGaussianNoise:
    """Add small sensor noise while preserving total_acc - body_acc."""

    def __init__(self, training_std, probability=0.25, std_ratio=0.005):
        for name, value in (
            ("probability", probability),
            ("std_ratio", std_ratio),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(
                    f"noise {name} must be a finite nonnegative number"
                )

        if probability > 1:
            raise ValueError("noise probability must be between 0 and 1")

        training_std = torch.as_tensor(
            training_std, dtype=torch.float32
        ).clone()

        if (
            training_std.shape != (NUM_CHANNELS,)
            or not torch.isfinite(training_std).all()
            or (training_std < 0).any()
        ):
            raise ValueError(
                "training_std must contain nine finite nonnegative values"
            )

        self.probability = float(probability)
        self.std_ratio = float(std_ratio)

        # Use body acceleration to scale acceleration noise.
        self.acc_std = training_std[3:6] * self.std_ratio
        self.gyro_std = training_std[6:9] * self.std_ratio

    def __call__(self, x):
        if x.shape != (WINDOW_SIZE, NUM_CHANNELS):
            raise ValueError("Expected one window with shape (128, 9)")

        if self.probability == 0 or self.std_ratio == 0:
            return x

        if self.probability < 1 and torch.rand(()).item() >= self.probability:
            return x

        acceleration_noise = torch.randn(
            (WINDOW_SIZE, 3),
            dtype=x.dtype,
            device=x.device,
        ) * self.acc_std.to(x)

        gyroscope_noise = torch.randn(
            (WINDOW_SIZE, 3),
            dtype=x.dtype,
            device=x.device,
        ) * self.gyro_std.to(x)

        noisy = x.clone()

        # Share acceleration noise so the implied gravity is preserved.
        noisy[:, 0:3] += acceleration_noise
        noisy[:, 3:6] += acceleration_noise
        noisy[:, 6:9] += gyroscope_noise

        return noisy


class TrainingAugmentation:
    """Apply orientation changes first, then optional measurement noise."""

    def __init__(self, rotation=None, noise=None):
        self.rotation = rotation
        self.noise = noise

    def __call__(self, x):
        if self.rotation is not None:
            x = self.rotation(x)
        if self.noise is not None:
            x = self.noise(x)
        return x


def resolve_augmentation(config=None):
    """Validate and fill defaults for the actual training transform."""
    if config is None:
        config = {}

    if not isinstance(config, dict) or set(config) - {"rotation", "noise"}:
        raise ValueError("augmentation supports only rotation and noise sections")

    rotation = config.get("rotation", {})
    allowed = {"enabled", "probability", "angle_jitter_degrees"}

    if not isinstance(rotation, dict) or set(rotation) - allowed:
        raise ValueError(
            "augmentation.rotation supports only enabled, probability, "
            "and angle_jitter_degrees"
        )

    enabled = rotation.get("enabled", False)
    probability = rotation.get("probability", 0.5)
    angle_jitter_degrees = rotation.get("angle_jitter_degrees", 0.0)

    if not isinstance(enabled, bool):
        raise ValueError("augmentation.rotation.enabled must be true or false")

    if isinstance(probability, bool) or not isinstance(probability, (int, float)):
        raise ValueError("augmentation.rotation.probability must be a number")

    # Validate settings even when augmentation is disabled.
    RandomYZRotation(
        probability=probability,
        angle_jitter_degrees=angle_jitter_degrees,
    )

    noise = config.get("noise", {})
    allowed_noise = {"enabled", "probability", "std_ratio"}

    if not isinstance(noise, dict) or set(noise) - allowed_noise:
        raise ValueError(
            "augmentation.noise supports only enabled, probability, "
            "and std_ratio"
        )

    noise_enabled = noise.get("enabled", False)
    noise_probability = noise.get("probability", 0.25)
    noise_std_ratio = noise.get("std_ratio", 0.005)

    if not isinstance(noise_enabled, bool):
        raise ValueError("augmentation.noise.enabled must be true or false")

    # Validate settings here; real training scales are supplied in train.py.
    RandomGaussianNoise(
        training_std=[1.0] * NUM_CHANNELS,
        probability=noise_probability,
        std_ratio=noise_std_ratio,
    )

    return {
        "rotation": {
            "enabled": enabled,
            "probability": float(probability),
            "angle_jitter_degrees": float(angle_jitter_degrees),
        },
        "noise": {
            "enabled": noise_enabled,
            "probability": float(noise_probability),
            "std_ratio": float(noise_std_ratio),
        },
    }