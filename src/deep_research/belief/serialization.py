"""Versioned user-belief loading, including pre-discriminator particle snapshots."""

from .gaussian import GaussianBelief
from .gaussian_user import GaussianUserBelief
from .particle import ParticleBelief
from .state import UserBelief


def load_belief(data: dict) -> UserBelief:
    if data.get("version", 1) != 1:
        raise ValueError("unsupported belief version")
    kind = data.get("type", "particles" if "particles" in data else None)
    implementations = {
        "gaussian": GaussianBelief,
        "particles": ParticleBelief,
        "gaussian_user": GaussianUserBelief,
    }
    if kind not in implementations:
        raise ValueError("unknown belief type")
    return implementations[kind].from_dict(data)
