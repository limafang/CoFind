"""Small typed LLM actions, separate from role state and workflow scheduling."""

from __future__ import annotations
from dataclasses import asdict
from ..utils.json import extract_json
from ..utils.trace import action_scope
from ..belief.state import UserBelief, Particle
from ..belief.gaussian import GaussianBelief
from ..inference.coupled_em import CoupledEMInference
from ..inference.structural_em import StructuralInference
from ..graph.llm import LLMProjector
from .base import BaseUserModel
from ..prompts.user import (
    INITIALIZE_PROMPT,
    INITIALIZE_REPAIR_PROMPT,
    render_user_action,
    reestimation_instruction,
)
from .estimation import BeliefEstimate, EstimationRequest

from ..llm.base import BaseLLM


def _nonzero_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value != 0


def respect_covariance_mode(parameters, mode):
    """Drop off-diagonal terms the declared covariance mode cannot represent.

    The re-estimation prompt asks the model to respect `covariance_mode`, but a model does not
    always comply, and a single correlation entry used to abort the whole user step. That was
    worse than a lost round: the failure also removed that round's convergence observation
    silently, so a run that never measured its user side looked exactly like one that measured
    it and found nothing.

    In diagonal mode an off-diagonal term is not information the belief can hold, so discarding
    it is a faithful projection onto the declared representation, not an invented estimate.
    Returns `(parameters, dropped_count)`.
    """
    if mode != "diagonal" or not isinstance(parameters, dict):
        return parameters, 0
    covariance = parameters.get("covariance")
    if not isinstance(covariance, list):
        return parameters, 0
    dropped, cleaned = 0, []
    for i, row in enumerate(covariance):
        if not isinstance(row, list):
            return parameters, 0
        cleaned.append(
            [0.0 if (j != i and _nonzero_number(value)) else value for j, value in enumerate(row)]
        )
        dropped += sum(1 for j, value in enumerate(row) if j != i and _nonzero_number(value))
    return ({**parameters, "covariance": cleaned} if dropped else parameters), dropped


class LLMUserModel(BaseUserModel):
    def __init__(
        self,
        model: BaseLLM,
        *,
        sample_count: int = 32,
        sample_seed: int = 0,
        projector=None,
        inference=None,
        max_axes: int = 8,
        stratified: bool = True,
        stratification_levels: int = 5,
        stratification_grid_axes: int = 2,
        particle_count: int = 6,
    ):
        if isinstance(sample_count, bool) or not isinstance(sample_count, int) or sample_count < 2:
            raise ValueError("E-step sample count must be an integer >= 2")
        self.model = model
        self.projector = projector or LLMProjector(model)
        self.inference = inference or CoupledEMInference()
        self.sample_count, self.sample_seed = sample_count, sample_seed
        if stratification_levels < 3 or stratification_levels % 2 == 0:
            raise ValueError("stratification_levels must be an odd integer >= 3")
        self.stratified = bool(stratified)
        self.stratification_levels = stratification_levels
        self.stratification_grid_axes = stratification_grid_axes
        # How many posterior particles the E step judges. A declared parameter, not a side effect
        # of how many axes the re-estimation happened to add: uncapped, that count ran 25 -> 37
        # and the E step cost 50 -> 74 model calls per round, which is what made runs slow.
        if (
            isinstance(particle_count, bool)
            or not isinstance(particle_count, int)
            or particle_count < 1
        ):
            raise ValueError("particle_count must be a positive integer")
        self.particle_count = particle_count
        if max_axes is not None and (
            isinstance(max_axes, bool) or not isinstance(max_axes, int) or max_axes < 1
        ):
            raise ValueError("max_axes must be a positive integer")
        self.max_axes = max_axes
        self.query = ""

    def _e_step_samples(self, belief: UserBelief):
        """Deterministic quadrature when available, so dispersion is reproducible across runs
        and low-probability decisive states are always represented with their true mass."""
        if getattr(self.inference, "research_state", False) and hasattr(belief, "balanced_samples"):
            return belief.balanced_samples(self.particle_count, self.sample_seed)
        if self.stratified:
            stratified = getattr(belief, "stratified_samples", None)
            if stratified is not None:
                return stratified(
                    levels=self.stratification_levels,
                    grid_axes=self.stratification_grid_axes,
                    budget=self.particle_count,
                )
        return belief.expectation_samples(self.sample_count, self.sample_seed)

    def initialize(self, query: str, context: str) -> UserBelief:
        self.query = query
        request = {"query": query, "context": context}
        data = None
        try:
            data = self._call("initialize", INITIALIZE_PROMPT, request)
            return self._initial_belief(data)
        except (ValueError, TypeError, KeyError) as exc:
            # Retry only invalid model output, not transport failures. Never repair
            # parameters locally or let an omitted rho fall through to Axis's default.
            repaired = self._call(
                "initialize",
                INITIALIZE_PROMPT + "\n" + INITIALIZE_REPAIR_PROMPT,
                {**request, "invalid_belief": data, "validation_error": str(exc)},
            )
            return self._initial_belief(repaired)

    @staticmethod
    def _initial_belief(data: dict) -> UserBelief:
        if (
            not isinstance(data, dict)
            or set(data) != {"axes", "mean", "covariance", "constraints"}
            or not isinstance(data["axes"], list)
            or not 0 <= len(data["axes"]) <= 5
        ):
            raise ValueError("initial belief exceeds schema/budget")
        required = {"id", "description", "low", "high", "rho"}
        if any(not isinstance(axis, dict) or set(axis) != required for axis in data["axes"]):
            raise ValueError(
                "each initial axis must explicitly include id, description, low, high and rho"
            )
        return GaussianBelief.from_dict(data)

    def evaluate(
        self,
        belief: UserBelief,
        claims: list[dict],
        research_value: float,
        projection: dict | None = None,
    ):
        """Measure how much the argument structure depends on the unresolved user intent.

        Preferred path: induce one structure per posterior sample (conditioned on that sample
        rendered as text) and measure structural dispersion. Fallback: the legacy four-symbol
        judgment, for projectors that cannot induce structures.
        """
        samples = self._e_step_samples(belief)
        assess_structures = getattr(self.inference, "assess_structures", None)
        if assess_structures is not None and hasattr(self.projector, "induce"):
            try:
                induction = self.projector.induce(
                    belief, claims, samples, projection, query=self.query
                )
            except NotImplementedError:
                induction = None
            if induction is not None:
                return assess_structures(
                    belief, induction, projection or {}, research_value, samples=samples
                )
        judgment = self.projector.judge(belief, claims, samples, projection)
        return self.inference.assess(
            belief, judgment.votes, judgment.questions, research_value, samples=samples
        )

    def reestimate(self, belief: UserBelief, request: EstimationRequest) -> BeliefEstimate:
        snapshot = belief.to_dict()
        payload = {
            **asdict(request),
            "belief": belief.estimation_parameters(),
            "distribution_type": snapshot["type"],
            "covariance_mode": snapshot.get("covariance_mode"),
            "constraints": snapshot.get("constraints", []),
            "history": snapshot.get("observations", []),
            "max_axes": self.max_axes,
        }
        # A projection can contain an older serialized belief in user_context.
        # Keep one authoritative prior instead of presenting contradictory copies.
        payload["projection"].pop("user_context", None)
        instruction = reestimation_instruction(snapshot["type"])
        if any(o.get("pending_estimation") for o in payload["history"]):
            payload["update_policy"] = (
                "Merge new research with answers marked pending_estimation. "
                "These answers already govern research but have not yet updated parameters. "
                "Use each once; older answers are constraints, not additional independent observations."
            )
        for attempt in range(2):
            data = None
            try:
                data = self._call("reestimate", instruction, payload)
                if (
                    set(data) != {"parameters", "explanation"}
                    or not isinstance(data["explanation"], str)
                    or not data["explanation"].strip()
                ):
                    raise ValueError("re-estimation needs complete parameters and an explanation")
                parameters, dropped = respect_covariance_mode(
                    data["parameters"], snapshot.get("covariance_mode")
                )
                candidate = belief.with_estimate(parameters)
                if dropped:
                    getattr(self.model, "observer", None) and self.model.observer.emit(
                        "belief.mode_projection",
                        f"Dropped {dropped} off-diagonal covariance terms: the belief is in "
                        f"{snapshot.get('covariance_mode')} mode",
                        dropped=dropped,
                        covariance_mode=snapshot.get("covariance_mode"),
                    )
                if self.max_axes is not None and len(candidate.axes) > self.max_axes:
                    raise ValueError(f"re-estimation exceeds {self.max_axes} axes")
                return BeliefEstimate(candidate.estimation_parameters(), data["explanation"])
            except (ValueError, TypeError, KeyError) as exc:
                if attempt:
                    raise
                payload = {**payload, "invalid_estimate": data, "repair_error": str(exc)}

    def _call(self, name, instruction, data):
        with action_scope(getattr(self.model, "observer", None), "user." + name):
            return extract_json(self.model.run(render_user_action(name, instruction, data)))
