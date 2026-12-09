"""Train-time transforms for HAR windows in physical units, before normalization."""
import math
import torch
import torch.nn.functional as F

from src.dataset import NUM_CHANNELS, WINDOW_SIZE

AUGMENTATION_SECTIONS = (
    "rotation",
    "noise",
    "jitter",
    "scale",
    "magnitude_warp",
    "time_warp",
    "time_mask",
)


def _require_window(x: torch.Tensor) -> torch.Tensor:
    if x.shape != (WINDOW_SIZE, NUM_CHANNELS):
        raise ValueError("Expected one window with shape (128, 9)")
    return x


def _chance(probability: float) -> bool:
    if probability <= 0:
        return False
    if probability >= 1:
        return True
    return torch.rand(()).item() < probability


def _validate_probability(name: str, probability) -> float:
    if isinstance(probability, bool) or not isinstance(probability, (int, float)):
        raise ValueError(f"{name}.probability must be a number")
    probability = float(probability)
    if not 0 <= probability <= 1 or probability != probability:
        raise ValueError(f"{name}.probability must be between 0 and 1")
    return probability


def _validate_enabled(name: str, enabled) -> bool:
    if not isinstance(enabled, bool):
        raise ValueError(f"{name}.enabled must be true or false")
    return enabled


def _linear_resample_curve(values: torch.Tensor, length: int) -> torch.Tensor:
    """Stretch a short knot vector to `length` samples with linear interpolation."""
    stretched = F.interpolate(
        values.reshape(1, 1, -1), size=length, mode="linear", align_corners=True
    )
    return stretched.reshape(length)


def rotate_yz_window(x: torch.Tensor, quarter_turns: int) -> torch.Tensor:
    """Rotate all three sensor vectors around x by 0, 90, 180, or 270 degrees.

    One rotation is applied to every timestep. Swaps include the necessary sign
    changes so these are proper rotations, not reflections of the coordinate frame.
    """
    _require_window(x)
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


class Compose:
    """Apply transforms in order. Used when more than one aug is enabled."""

    def __init__(self, transforms):
        self.transforms = list(transforms)

    def __call__(self, x):
        for transform in self.transforms:
            x = transform(x)
        return x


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


class RandomJitter:
    """Add independent Gaussian noise to every sample (sensor noise)."""

    def __init__(self, probability=0.5, std=0.02):
        self.probability = _validate_probability("jitter", probability)
        if isinstance(std, bool) or not isinstance(std, (int, float)) or std < 0 or std != std:
            raise ValueError("jitter.std must be a non-negative number")
        self.std = float(std)

    def __call__(self, x):
        x = _require_window(x)
        if not _chance(self.probability) or self.std == 0:
            return x
        return x + torch.randn_like(x) * self.std


class RandomScale:
    """Multiply the whole window by one random factor (intensity variation)."""

    def __init__(self, probability=0.5, min_scale=0.9, max_scale=1.1):
        self.probability = _validate_probability("scale", probability)
        for name, value in (("min_scale", min_scale), ("max_scale", max_scale)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
                raise ValueError(f"scale.{name} must be a number")
        if min_scale <= 0 or max_scale <= 0 or min_scale > max_scale:
            raise ValueError("scale needs 0 < min_scale <= max_scale")
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)

    def __call__(self, x):
        x = _require_window(x)
        if not _chance(self.probability):
            return x
        factor = self.min_scale + (self.max_scale - self.min_scale) * torch.rand(()).item()
        return x * factor


class RandomMagnitudeWarp:
    """Smooth random amplitude curve shared across all channels."""

    def __init__(self, probability=0.5, sigma=0.2, knots=4):
        self.probability = _validate_probability("magnitude_warp", probability)
        if isinstance(sigma, bool) or not isinstance(sigma, (int, float)) or sigma < 0 or sigma != sigma:
            raise ValueError("magnitude_warp.sigma must be a non-negative number")
        if not isinstance(knots, int) or isinstance(knots, bool) or knots < 1:
            raise ValueError("magnitude_warp.knots must be a positive int")
        self.sigma = float(sigma)
        self.knots = knots

    def __call__(self, x):
        x = _require_window(x)
        if not _chance(self.probability) or self.sigma == 0:
            return x
        knot_values = torch.randn(self.knots + 2) * self.sigma + 1.0
        curve = _linear_resample_curve(knot_values, WINDOW_SIZE)
        return x * curve.unsqueeze(1)


class RandomTimeWarp:
    """Smoothly stretch/compress time, then resample back to length 128."""

    def __init__(self, probability=0.5, sigma=0.2, knots=4):
        self.probability = _validate_probability("time_warp", probability)
        if isinstance(sigma, bool) or not isinstance(sigma, (int, float)) or sigma < 0 or sigma != sigma:
            raise ValueError("time_warp.sigma must be a non-negative number")
        if not isinstance(knots, int) or isinstance(knots, bool) or knots < 1:
            raise ValueError("time_warp.knots must be a positive int")
        self.sigma = float(sigma)
        self.knots = knots

    def __call__(self, x):
        x = _require_window(x)
        if not _chance(self.probability) or self.sigma == 0:
            return x
        speeds = (torch.randn(self.knots + 2) * self.sigma + 1.0).clamp(min=0.1)
        speed_curve = _linear_resample_curve(speeds, WINDOW_SIZE)
        positions = torch.cumsum(speed_curve, dim=0)
        positions = (positions - positions[0]) / (positions[-1] - positions[0]) * (WINDOW_SIZE - 1)
        floor = positions.long().clamp(0, WINDOW_SIZE - 2)
        weight = (positions - floor.to(dtype=positions.dtype)).unsqueeze(1)
        return x[floor] * (1.0 - weight) + x[floor + 1] * weight


class RandomTimeMask:
    """Zero one or more short contiguous spans (dropout along time)."""

    def __init__(self, probability=0.5, max_width=12, num_masks=2):
        self.probability = _validate_probability("time_mask", probability)
        if not isinstance(max_width, int) or isinstance(max_width, bool) or max_width < 1:
            raise ValueError("time_mask.max_width must be a positive int")
        if not isinstance(num_masks, int) or isinstance(num_masks, bool) or num_masks < 1:
            raise ValueError("time_mask.num_masks must be a positive int")
        self.max_width = max_width
        self.num_masks = num_masks

    def __call__(self, x):
        x = _require_window(x)
        if not _chance(self.probability):
            return x
        out = x.clone()
        for _ in range(self.num_masks):
            width = int(torch.randint(1, self.max_width + 1, ()).item())
            start_max = WINDOW_SIZE - width
            start = 0 if start_max <= 0 else int(torch.randint(0, start_max + 1, ()).item())
            out[start : start + width] = 0
        return out


def resolve_augmentation(config=None):
    """Validate and fill defaults so saved configs describe the actual transform."""
    if config is None:
        config = {}
    if not isinstance(config, dict) or set(config) - set(AUGMENTATION_SECTIONS):
        raise ValueError(
            "augmentation supports only rotation, noise, jitter, scale, "
            "magnitude_warp, time_warp, and time_mask sections"
        )

    rotation = config.get("rotation", {})
    if not isinstance(rotation, dict) or set(rotation) - {"enabled", "probability", "angle_jitter_degrees"}:
        raise ValueError("augmentation.rotation supports enabled, probability, and angle_jitter_degrees")
    rotation_enabled = _validate_enabled("augmentation.rotation", rotation.get("enabled", False))
    rotation_probability = _validate_probability(
        "augmentation.rotation", rotation.get("probability", 0.5)
    )
    angle_jitter = rotation.get("angle_jitter_degrees", 0.0)
    RandomYZRotation(rotation_probability, angle_jitter)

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


    jitter = config.get("jitter", {})
    if not isinstance(jitter, dict) or set(jitter) - {"enabled", "probability", "std"}:
        raise ValueError("augmentation.jitter supports only enabled, probability, and std")
    jitter_enabled = _validate_enabled("augmentation.jitter", jitter.get("enabled", False))
    jitter_probability = _validate_probability("augmentation.jitter", jitter.get("probability", 0.5))
    jitter_std = jitter.get("std", 0.02)
    RandomJitter(jitter_probability, jitter_std)

    scale = config.get("scale", {})
    if not isinstance(scale, dict) or set(scale) - {"enabled", "probability", "min_scale", "max_scale"}:
        raise ValueError(
            "augmentation.scale supports only enabled, probability, min_scale, and max_scale"
        )
    scale_enabled = _validate_enabled("augmentation.scale", scale.get("enabled", False))
    scale_probability = _validate_probability("augmentation.scale", scale.get("probability", 0.5))
    min_scale = scale.get("min_scale", 0.9)
    max_scale = scale.get("max_scale", 1.1)
    RandomScale(scale_probability, min_scale, max_scale)

    magnitude_warp = config.get("magnitude_warp", {})
    if not isinstance(magnitude_warp, dict) or set(magnitude_warp) - {
        "enabled", "probability", "sigma", "knots"
    }:
        raise ValueError(
            "augmentation.magnitude_warp supports only enabled, probability, sigma, and knots"
        )
    magnitude_enabled = _validate_enabled(
        "augmentation.magnitude_warp", magnitude_warp.get("enabled", False)
    )
    magnitude_probability = _validate_probability(
        "augmentation.magnitude_warp", magnitude_warp.get("probability", 0.5)
    )
    magnitude_sigma = magnitude_warp.get("sigma", 0.2)
    magnitude_knots = magnitude_warp.get("knots", 4)
    RandomMagnitudeWarp(magnitude_probability, magnitude_sigma, magnitude_knots)

    time_warp = config.get("time_warp", {})
    if not isinstance(time_warp, dict) or set(time_warp) - {
        "enabled", "probability", "sigma", "knots"
    }:
        raise ValueError(
            "augmentation.time_warp supports only enabled, probability, sigma, and knots"
        )
    time_warp_enabled = _validate_enabled(
        "augmentation.time_warp", time_warp.get("enabled", False)
    )
    time_warp_probability = _validate_probability(
        "augmentation.time_warp", time_warp.get("probability", 0.5)
    )
    time_warp_sigma = time_warp.get("sigma", 0.2)
    time_warp_knots = time_warp.get("knots", 4)
    RandomTimeWarp(time_warp_probability, time_warp_sigma, time_warp_knots)

    time_mask = config.get("time_mask", {})
    if not isinstance(time_mask, dict) or set(time_mask) - {
        "enabled", "probability", "max_width", "num_masks"
    }:
        raise ValueError(
            "augmentation.time_mask supports only enabled, probability, max_width, and num_masks"
        )
    time_mask_enabled = _validate_enabled(
        "augmentation.time_mask", time_mask.get("enabled", False)
    )
    time_mask_probability = _validate_probability(
        "augmentation.time_mask", time_mask.get("probability", 0.5)
    )
    max_width = time_mask.get("max_width", 12)
    num_masks = time_mask.get("num_masks", 2)
    RandomTimeMask(time_mask_probability, max_width, num_masks)

    return {
        "rotation": {"enabled": rotation_enabled, "probability": rotation_probability,
                     "angle_jitter_degrees": float(angle_jitter)},
        "noise": {"enabled": noise_enabled, "probability": float(noise_probability),
                  "std_ratio": float(noise_std_ratio)},
        "jitter": {
            "enabled": jitter_enabled,
            "probability": jitter_probability,
            "std": float(jitter_std),
        },
        "scale": {
            "enabled": scale_enabled,
            "probability": scale_probability,
            "min_scale": float(min_scale),
            "max_scale": float(max_scale),
        },
        "magnitude_warp": {
            "enabled": magnitude_enabled,
            "probability": magnitude_probability,
            "sigma": float(magnitude_sigma),
            "knots": int(magnitude_knots),
        },
        "time_warp": {
            "enabled": time_warp_enabled,
            "probability": time_warp_probability,
            "sigma": float(time_warp_sigma),
            "knots": int(time_warp_knots),
        },
        "time_mask": {
            "enabled": time_mask_enabled,
            "probability": time_mask_probability,
            "max_width": int(max_width),
            "num_masks": int(num_masks),
        },
    }


def build_augmentation(resolved, training_std=None):
    """Build the train-only transform from a resolved augmentation config.

    Returns None when nothing is enabled. A single enabled transform is returned
    directly; multiple enabled transforms are wrapped in Compose.
    """
    transforms = []
    rotation = resolved["rotation"]
    if rotation["enabled"]:
        transforms.append(RandomYZRotation(rotation["probability"], rotation["angle_jitter_degrees"]))
    noise = resolved["noise"]
    if noise["enabled"]:
        if training_std is None:
            raise ValueError("Gaussian noise requires original training standard deviations")
        transforms.append(RandomGaussianNoise(training_std, noise["probability"], noise["std_ratio"]))
    jitter = resolved["jitter"]
    if jitter["enabled"]:
        transforms.append(RandomJitter(jitter["probability"], jitter["std"]))
    scale = resolved["scale"]
    if scale["enabled"]:
        transforms.append(RandomScale(scale["probability"], scale["min_scale"], scale["max_scale"]))
    magnitude_warp = resolved["magnitude_warp"]
    if magnitude_warp["enabled"]:
        transforms.append(
            RandomMagnitudeWarp(
                magnitude_warp["probability"], magnitude_warp["sigma"], magnitude_warp["knots"]
            )
        )
    time_warp = resolved["time_warp"]
    if time_warp["enabled"]:
        transforms.append(
            RandomTimeWarp(time_warp["probability"], time_warp["sigma"], time_warp["knots"])
        )
    time_mask = resolved["time_mask"]
    if time_mask["enabled"]:
        transforms.append(
            RandomTimeMask(time_mask["probability"], time_mask["max_width"], time_mask["num_masks"])
        )
    if not transforms:
        return None
    if len(transforms) == 1:
        return transforms[0]
    return Compose(transforms)
