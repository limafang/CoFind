"""Gaussian latent belief; decoded integration points are derived, never LLM states."""

from copy import deepcopy
from dataclasses import asdict
import hashlib
import math
import random
import re
from statistics import NormalDist

from .state import UserBelief, Axis, Particle
from ..inference.factor_status import normalize


class GaussianUserBelief(UserBelief):
    def __init__(self, factors, *, count=6, seed=20261202, observations=None, revision=0):
        self.factors = normalize(factors)
        for f in self.factors:
            if f["mode"] == "numeric":
                f["options"] = numeric_options(f)
        self.count, self.seed = count, seed
        self.observations = deepcopy(observations or [])
        self.revision = revision
        self.axes = [
            Axis(f["id"], f["description"], f["rho"], f["options"][0], f["options"][-1])
            for f in self.factors
        ]
        self.validate()

    def validate(self):
        self.validate_axes()
        if type(self.count) is not int or self.count < 2 or type(self.seed) is not int:
            raise ValueError("Invalid integration count/seed")
        for f in self.factors:
            if (f["status"] == "confirmed") != (f.get("fixed_value") is not None):
                raise ValueError("Only confirmed factors have fixed_value; confirmed requires it")
            options = f["options"]
            known = f.get("known_conditions", [])
            if not isinstance(known, list) or any(
                not isinstance(x, str) or not x.strip() for x in known
            ):
                raise ValueError("Known conditions must be explicit text conditions")
            if (
                not options
                or len(set(options)) != len(options)
                or any(not isinstance(x, str) or not x.strip() for x in options)
            ):
                raise ValueError("Distinct nonempty semantic options required")
            if any(
                re.fullmatch(
                    r"(?i)(unknown|unsure|not sure|undecided|not (yet )?(specified|decided|determined|considered|segmented)|to be determined)",
                    x.strip(),
                )
                for x in options
            ):
                raise ValueError(
                    "Uncertainty placeholders belong in the distribution, not as sampled options"
                )
            if f["mode"] not in ("binary", "ordinal", "nominal", "numeric"):
                raise ValueError("Unknown decoding mode")
            if f["mode"] == "binary" and len(options) != 2:
                raise ValueError("Binary decoding needs exactly two options")
            if f["mode"] == "numeric":
                if f["transform"] not in ("identity", "log"):
                    raise ValueError("Unknown numeric transform")
                if not all(isinstance(f[k], str) and f[k].strip() for k in ("unit", "scope")):
                    raise ValueError("Numeric factor needs unit and scope")
                cuts = f["cutpoints"]
                if (
                    not cuts
                    or any(
                        isinstance(x, bool)
                        or not isinstance(x, (float, int))
                        or not math.isfinite(x)
                        for x in cuts
                    )
                    or cuts != sorted(set(cuts))
                ):
                    raise ValueError("Numeric cutpoints must be ordered finite physical values")
            n = len(options) if f["mode"] == "nominal" else 1
            if len(f["mean"]) != n or len(f["std"]) != n:
                raise ValueError("Gaussian coordinate count does not match decoder")
            for x in f["mean"] + f["std"]:
                if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
                    raise ValueError("Gaussian parameters must be finite numbers")
            if any(x <= 0 for x in f["std"]):
                raise ValueError(
                    "Use positive standard deviations; fixed_value encodes confirmed facts"
                )
            if f.get("fixed_value") is not None and (
                not isinstance(f["fixed_value"], str) or not f["fixed_value"].strip()
            ):
                raise ValueError("fixed_value must be null or a nonempty user-supported value")

    def estimation_parameters(self):
        return {"axes": [asdict(a) for a in self.axes], "gaussian_factors": deepcopy(self.factors)}

    def to_dict(self):
        return dict(
            type="gaussian_user",
            version=1,
            **self.estimation_parameters(),
            count=self.count,
            seed=self.seed,
            observations=deepcopy(self.observations),
            revision=self.revision,
            particles=[],
            constraints=self.constraints,
            particles_are="None; analytic Gaussian marginals used without persona particle sampling",
        )

    @classmethod
    def from_dict(cls, data):
        return cls(
            data["gaussian_factors"],
            count=data.get("count", 6),
            seed=data.get("seed", 20261202),
            observations=data.get("observations"),
            revision=data.get("revision", 0),
        )

    def with_estimate(self, parameters):
        if set(parameters) != {"axes", "gaussian_factors"}:
            raise ValueError("Only complete Gaussian parameters may replace a belief")
        candidate = self.from_dict({**self.to_dict(), **deepcopy(parameters)})
        if candidate.estimation_parameters()["axes"] != parameters["axes"]:
            raise ValueError("Axes disagree with Gaussian factor definitions")
        return candidate

    @property
    def constraints(self):
        return list(dict.fromkeys(c for f in self.factors for c in f.get("known_conditions", [])))

    def integration(self, count=None, seed=None):
        """Randomized LHS with fixed per-coordinate seeds; equal quadrature weights.

        Each unlabelled stratum has equal probability. Independent permutations/jitter
        across coordinates; adding a factor does not redraw existing coordinates.
        Six points approximate, and do not exhaust, the joint Gaussian distribution.
        """
        count = self.count if count is None else count
        seed = self.seed if seed is None else seed
        values = [dict() for _ in range(count)]
        latent = [dict() for _ in range(count)]
        standard = [dict() for _ in range(count)]
        physical = [dict() for _ in range(count)]
        normal = NormalDist()
        for f in self.factors:
            rows = [[] for _ in range(count)]
            for j, (mu, sd) in enumerate(zip(f["mean"], f["std"])):
                coordinate = f["options"][j] if f["mode"] == "nominal" else "scalar"
                digest = hashlib.sha256(f"{seed}:{f['id']}:{coordinate}".encode()).digest()
                rng = random.Random(int.from_bytes(digest[:8], "big"))
                draws = [normal.inv_cdf((i + rng.random()) / count) for i in range(count)]
                rng.shuffle(draws)
                for i, x in enumerate(draws):
                    rows[i].append(mu + sd * x)
                    standard[i].setdefault(f["id"], []).append(x)
            for i, row in enumerate(rows):
                latent[i][f["id"]] = row
                if f.get("fixed_value") is not None:
                    value = f["fixed_value"]
                elif f["mode"] == "numeric":
                    # Compare in latent space for log transforms: avoids overflow and
                    # preserves the exact physical-interval partition.
                    cuts = (
                        [math.log(x) if x > 0 else -math.inf for x in f["cutpoints"]]
                        if f["transform"] == "log"
                        else f["cutpoints"]
                    )
                    index = sum(row[0] >= x for x in cuts)
                    value = f["options"][index]
                    number = (
                        math.exp(row[0])
                        if f["transform"] == "log" and -745 < row[0] < 709
                        else row[0]
                        if f["transform"] == "identity"
                        else None
                    )
                    physical[i][f["id"]] = dict(
                        value=number, unit=f["unit"], scope=f["scope"], interval=value
                    )
                elif f["mode"] == "nominal":
                    value = f["options"][max(range(len(row)), key=lambda j: row[j])]
                else:
                    # Two options -> threshold 0; K ordered options -> K-1 unit-spaced boundaries.
                    k = len(f["options"])
                    index = sum(row[0] >= j - k / 2 for j in range(1, k))
                    value = f["options"][index]
                known = f.get("known_conditions", [])
                values[i][f["id"]] = (
                    f"Known conditions: {'; '.join(known)}. Conditional remaining value: {value}"
                    if known
                    else value
                )
        samples = [Particle(f"gauss{i:03d}", v, 1 / count) for i, v in enumerate(values)]
        return samples, dict(
            seed=seed,
            count=count,
            standard_normal=standard,
            latent=latent,
            physical=physical,
            decoded=[asdict(p) for p in samples],
            sampling="randomized LHS; fixed common random numbers across updates",
            normalization="equal 1/N weights; no Gaussian-density reweighting",
            independent_latents=True,
        )

    @property
    def particles(self):
        return self.integration()[0]

    def expectation_samples(self, count=32, seed=0):
        return self.integration()[0]

    def sample(self, count, seed=0, extreme=False):
        if extreme:
            raise ValueError("Stress probes are not used for Gaussian-user scoring")
        return self.integration(count, seed)[0]

    def condition(self, likelihoods, *, samples=None):
        raise NotImplementedError(
            "Use evidence-conditioned Gaussian parameter updates, not finite-state reweighting"
        )


def numeric_options(f):
    cuts = f["cutpoints"]
    unit = f["unit"]
    scope = f["scope"]
    if not cuts:
        raise ValueError("Numeric decoder needs cutpoints")

    def fmt(x):
        return format(x, ".6g")

    labels = (
        [f"Below {fmt(cuts[0])}"]
        + [f"{fmt(a)} to below {fmt(b)}" for a, b in zip(cuts, cuts[1:])]
        + [f"{fmt(cuts[-1])} or more"]
    )
    return [f"{label} {unit} ({scope})" for label in labels]
