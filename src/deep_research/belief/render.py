"""Render a posterior sample into natural language.

Why this module exists
----------------------
Measured directly (2x2 conflict test, two models): when numeric coordinates and a natural
language sentence disagree, the sentence decides and the coordinates are ignored. The shipped
E-step conditions the model on a numeric vector, so all posterior samples produced identical
judgments and dispersion was identically zero.

The distribution and the sampling are unchanged. This only changes how a *single drawn sample*
is presented to the model: the numbers stay for arithmetic, the sentence is what the model reads.

Rendering contract
------------------
faithful   every clause traces to one axis anchor plus that sample's coordinate;
           no clause introduces information the axes do not carry
deterministic  the same sample always renders to the same text
comparable two samples that differ only slightly get texts that differ only slightly
"""

from __future__ import annotations

from .state import Axis, Particle

# (upper bound, side, intensifier). A coordinate falls in the first band it is below.
_BANDS = (
    (-1.5, "low", "非常"),
    (-0.5, "low", "比较"),
    (0.5, None, None),
    (1.5, "high", "比较"),
    (float("inf"), "high", "非常"),
)


def band(value: float) -> tuple[str | None, str | None]:
    """Return (side, intensifier) for a coordinate, or (None, None) when it is near the midpoint."""
    for upper, side, strength in _BANDS:
        if value < upper:
            return side, strength
    return "high", "非常"


def render_axis(axis: Axis, value) -> str:
    """One deterministic sentence for one axis."""
    if isinstance(value, str):  # categorical axis: the value is the option
        return f"在「{axis.description}」上，这位用户选择的是：{value}。"
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"axis {axis.id!r} needs a numeric coordinate or a categorical option")
    side, strength = band(number)
    if side is None:
        return f"在「{axis.description}」上，这位用户没有明显倾向（{axis.low} 与 {axis.high} 都可以接受）。"
    anchor = axis.low if side == "low" else axis.high
    return f"在「{axis.description}」上，这位用户{strength}倾向于：{anchor}。"


def render_sample(axes: list[Axis], sample: Particle) -> str:
    """Deterministic natural-language description of one drawn preference state."""
    missing = [a.id for a in axes if a.id not in sample.preferences]
    if missing:
        raise ValueError(f"sample {sample.id!r} is missing axes: {missing}")
    lines = [f"这是一个假设的用户状态（编号 {sample.id}，不是真实回答）："]
    lines.extend("  - " + render_axis(a, sample.preferences[a.id]) for a in axes)
    return "\n".join(lines)


def render_samples(axes: list[Axis], samples: list[Particle]) -> str:
    """Convenience block for prompts that show several states at once."""
    return "\n\n".join(render_sample(axes, s) for s in samples)


def render_hypotheses(axes: list[Axis], belief, top_k: int = 3):
    """Describe the current hypotheses in words, heaviest first.

    The projector and the researcher receive this instead of a numeric dump: measured
    behaviour is that a model does not act on coordinates, but does act on a sentence.
    Returns (hypothesis_lines, mode) where mode is 'particles' or 'mean'.
    """
    if not axes:
        return ["  当前没有需要按用户偏好区分的活跃维度；继续按研究问题组织证据。"], "mean"
    particles = getattr(belief, "particles", None) or []
    weighted = [p for p in particles if float(getattr(p, "weight", 0.0)) > 0]
    if weighted:
        ranked = sorted(weighted, key=lambda p: (-float(p.weight), p.id))[:top_k]
        lines = []
        for index, particle in enumerate(ranked, 1):
            share = float(particle.weight)
            lines.append(
                f"  可能{'一二三四五'[index - 1]}（权重 {share:.0%}）："
                + render_sample(axes, particle).split("\n", 1)[1].strip()
            )
        return lines, "particles"

    mean = getattr(belief, "mean", None)
    if mean is None:
        return [], "unknown"
    point = Particle("mean", {a.id: mean[i] for i, a in enumerate(axes)}, 1.0)
    return [
        "  当前最优估计（均值点）：" + render_sample(axes, point).split("\n", 1)[1].strip()
    ], "mean"


def render_uncertain_axes(axes: list[Axis], threshold: float = 0.45) -> list[str]:
    """Axes the system believes the user cannot currently clarify: not preferences, just gaps."""
    return [f"{a.description}（rho={a.rho:.2f}）" for a in axes if float(a.rho) < threshold]


def render_high_variance_axes(axes: list[Axis], belief, threshold: float = 1.0) -> list[str]:
    """Axes the system is most unsure about (Gaussian covariance diagonal)."""
    covariance = getattr(belief, "covariance", None)
    if not covariance:
        return []
    out = []
    for index, axis in enumerate(axes):
        try:
            variance = float(covariance[index][index])
        except (IndexError, TypeError):
            continue
        if variance >= threshold:
            out.append(f"{axis.description}（方差 {variance:.2f}）")
    return out
