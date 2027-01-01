"""Isolated Gaussian parameter estimation with deterministic user-state rendering."""

from copy import deepcopy
from hashlib import sha256
import json
import logging
from math import hypot
import re
from deep_research.belief.gaussian_user import GaussianUserBelief
from deep_research.user.plan_graph import PlanGraphUserModel
from deep_research.user.estimation import BeliefEstimate
from deep_research.utils.json import extract_json
from deep_research.utils.trace import action_scope, trace_context

from ..prompts import factor_inventory
from ..prompts.gaussian_user import INITIAL, UPDATE
from .gaussian_refinement import apply_update
from .gaussian_update_input import build_update_input
from ..inference.factor_status import FACTOR_STATUSES, guard_updates, normalize


def flatten_factor_decoders(factors):
    """Accept equivalent nested decoder fields without inventing semantic values."""
    result = deepcopy(factors)
    for factor in result:
        decoder = factor.pop("decoder", None)
        if decoder is None:
            continue
        if not isinstance(decoder, dict):
            raise ValueError("Factor decoder must be an object")
        if decoder.get("type", factor["mode"]) != factor["mode"]:
            raise ValueError("Decoder type conflicts with factor mode")
        for key in ("options", "unit", "scope", "transform", "cutpoints"):
            if key in decoder:
                if key in factor and factor[key] != decoder[key]:
                    raise ValueError("Conflicting decoder field: " + key)
                factor[key] = decoder[key]
        if "boundaries" in decoder:
            count = len(factor.get("options", []))
            expected = [j - count / 2 for j in range(1, count)]
            if factor["mode"] != "ordinal" or decoder["boundaries"] != expected:
                raise ValueError("Decoder boundaries conflict with fixed ordinal mapping")
    return result


def fill_default_priors(factors):
    """Fill omitted initialization fields on the decoded factors."""
    for factor in factors:
        lean = factor.pop("lean", None)
        mode = factor["mode"]
        if mode in ("binary", "ordinal", "nominal"):
            count = len(factor["options"])
            if mode == "binary" and count > 2:
                factor["mode"] = mode = "nominal"
            elif mode == "nominal" and count == 2:
                factor["mode"] = mode = "binary"
                # The difference of the two legacy Gaussian coordinates determines the winner.
                if "mean" in factor and len(factor["mean"]) == 2:
                    first, second = factor["mean"]
                    factor["mean"] = [second - first]
                if (
                    "std" in factor
                    and len(factor["std"]) == 2
                    and all(sd > 0 for sd in factor["std"])
                ):
                    factor["std"] = [hypot(*factor["std"])]
            dimensions = count if mode == "nominal" else 1
            if "mean" not in factor:
                mean = [0.0] * dimensions
                if type(lean) is int and 0 <= lean < count:
                    if mode == "nominal":
                        mean[lean] = 0.6
                    elif mode == "binary":
                        mean[0] = -0.6 if lean == 0 else 0.6
                    else:
                        mean[0] = lean - (count - 1) / 2.0
                factor["mean"] = mean
            factor.setdefault("std", [1.0] * dimensions)
        factor.setdefault("fixed_value", None)
        factor.setdefault("known_conditions", [])
        factor.setdefault("reason", "Initial factor encoding")
    return factors


def remove_uncertainty_options(factors):
    """Enforce the declared substantive-options decoder without another model call.

    Only exact generic missing-value sentinels are removed. Nominal coordinates follow
    their option indices; no means, standard deviations or user facts are invented.
    """
    result = deepcopy(factors)
    audit = []
    for f in result:
        if f["mode"] == "numeric":
            continue
        indices = [
            i
            for i, x in enumerate(f["options"])
            if re.fullmatch(
                r"(?i)(unknown|unsure|not sure|undecided|not (yet )?(specified|decided|determined|considered|segmented)|to be determined)",
                x.strip(),
            )
        ]
        if not indices:
            continue
        keep = [i for i in range(len(f["options"])) if i not in indices]
        if not keep:
            raise ValueError("Factor has no substantive alternative")
        if f["mode"] == "nominal":
            if len(f["mean"]) != len(f["options"]) or len(f["std"]) != len(f["options"]):
                raise ValueError("Cannot filter malformed Gaussian coordinates")
            f["mean"] = [f["mean"][i] for i in keep]
            f["std"] = [f["std"][i] for i in keep]
        audit.append(dict(id=f["id"], removed=[f["options"][i] for i in indices]))
        f["options"] = [f["options"][i] for i in keep]
    return result, audit


class GaussianUserModel(PlanGraphUserModel):
    """Default Gaussian user adapter with native local decision-rule scoring."""

    def __init__(
        self,
        model,
        *,
        rule_voi_agg="noisy_or",
        rule_voi_metric="evpi",
        rule_rho_min=0.0,
        factor_batch_threshold=0.12,
        **kwargs,
    ):
        if rule_voi_agg not in ("noisy_or", "max", "mean", "sum"):
            raise ValueError("Unknown aggregation")
        if rule_voi_metric not in ("evpi", "gini") or not 0 <= rule_rho_min <= 1:
            raise ValueError("Invalid rule metric or rho floor")
        kwargs.setdefault("user_factors", True)
        kwargs.setdefault("reuse_stable_inputs", True)
        kwargs.setdefault("efficient_graphs", True)
        super().__init__(model, factor_batch_threshold=factor_batch_threshold, **kwargs)
        self.rule_voi_agg = rule_voi_agg
        self._rule_table_cache = {}
        self._rule_fixed_context = {}
        self.rule_voi_metric = rule_voi_metric
        self.rule_rho_min = rule_rho_min
        self._recently_asked_ids = set()
        self._ask_cooldown = set()
        self._factor_ask_count = {}
        self._asked_options_snapshot = {}
        self.belief_audit = []
        self.pending_plan_sync = False

    def mark_asked_factors(self, factor_ids):
        for fid in factor_ids or ():
            if isinstance(fid, str) and fid:
                self._recently_asked_ids.add(fid)
                self._factor_ask_count[fid] = self._factor_ask_count.get(fid, 0) + 1

    def mark_skipped_factors(self, factor_ids, belief=None):
        skipped = {
            fid
            for fid in factor_ids
            if isinstance(fid, str)
            and fid
            and self.factor_status.get(fid, {}).get("state")
            not in ("confirmed", "irrelevant", "unavailable")
        }
        self._ask_cooldown.update(skipped)
        if belief is not None and skipped:
            changed = False
            for f in belief.factors:
                if f["id"] in skipped and f["status"] == "askable":
                    f["status"] = "need_research"
                    f["rho"] = min(f["rho"], 0.3)
                    changed = True
            if changed:
                self._commit_metadata(belief)

    def _actual(self, belief):
        """Deterministic plan-derived view; decision-rules mode skips LLM plan_graph.update."""
        concepts = [{"title": self.query or "Research", "parent": None}]
        for g in (self.plan or {}).get("goals", []):
            text = (g.get("text") or "").strip()
            if text:
                concepts.append({"title": text, "parent": 0})
        shared = {"concepts": concepts, "next_research": []}
        changed = self.previous_graph != shared
        result = {
            "shared_graph": shared,
            "world_change": {
                "changed": changed,
                "reason": "Deterministic plan-derived view; decision-rules skips LLM plan_graph.update",
            },
            "actual_graph_skipped": True,
        }
        self._last_actual = deepcopy(result)
        self._last_actual_input_key = self._stable_input_key(belief)
        return result

    def _score(self, belief):
        from ..inference.decision_rules.scorer import score

        return score(self, belief)

    def _stable_input_key(self, belief):
        if self.pending_plan_sync:
            return None
        key = super()._stable_input_key(belief)
        if key is None:
            return None
        return sha256(
            json.dumps(
                [
                    key,
                    sorted(self._ask_cooldown),
                    self.rule_voi_metric,
                    getattr(self, "_consecutive_asks", 0),
                    sorted(getattr(self, "_research_covered", ())),
                    getattr(self, "_confirmed_projection", {}),
                    self.rule_rho_min,
                ]
            ).encode()
        ).hexdigest()

    def _remember_stable_assessment(self, belief, result, round_no):
        if result.research_state.get("empty_question_skipped"):
            return
        return super()._remember_stable_assessment(belief, result, round_no)

    def bind_belief(self, query, context, belief):
        if not isinstance(belief, GaussianUserBelief):
            raise ValueError("decision-rules requires gaussian_user belief")
        self.query, self.public_context = query, context
        self._commit_metadata(belief)

    def _model_json(self, action, prompt, payload):
        version = {
            "user.initialize_factors": "gaussian-user.v8-flat-priors",
            "user.factor_dependencies": factor_inventory.VERSION,
            "user.reestimate": "gaussian-user.option-mass.v1",
        }.get(action, "gaussian-user.v3-conditional-refinement")
        with action_scope(getattr(self.model, "observer", None), action, prompt_version=version):
            return extract_json(
                self.model.run(prompt + "\n" + json.dumps(payload, ensure_ascii=False))
            )

    def _commit_metadata(self, belief):
        status = {}
        conditions = []
        for f in belief.factors:
            if f["status"] not in FACTOR_STATUSES:
                raise ValueError("Invalid factor status")
            if (f["status"] == "confirmed") != (f.get("fixed_value") is not None):
                raise ValueError("Only confirmed factors have fixed_value; all confirmed need it")
            status[f["id"]] = {"state": f["status"], "reason": f["reason"]}
            values = list(f["options"])
            if f.get("fixed_value") is not None and f["fixed_value"] not in values:
                values.append(f["fixed_value"])
            conditions.append(
                dict(
                    id=f["id"],
                    description=f["description"],
                    display_name=f["description"],
                    values=values,
                )
            )
        self.factor_status = status
        self.factor_contracts = {"conditions": conditions}
        self.factor_coverage = []

    def _audit(self, belief, stage, explanation):
        sampling = dict(method="analytic_gaussian_local_integration", particles_generated=False)
        row = dict(
            stage=stage,
            trace=dict(trace_context.get()),
            parameters=belief.estimation_parameters(),
            sampling=sampling,
            explanation=explanation,
        )
        self.belief_audit.append(row)
        observer = getattr(self.model, "observer", None)
        if observer:
            observer.emit("user.gaussian.audit", "Gaussian belief updated", **row)

    def initialize(self, query, context):
        self.query, self.public_context = query, context
        payload = dict(query=query, public_context=context)
        inventory = self._model_json("user.factor_dependencies", factor_inventory.PROMPT, payload)
        conditions = validate_minimal(inventory)
        raw = self._model_json(
            "user.initialize_factors", INITIAL, dict(payload, inventory=conditions)
        )
        if (
            not isinstance(raw, dict)
            or not isinstance(raw.get("factors"), list)
            or not raw["factors"]
        ):
            raise ValueError("Gaussian initialization requires factors")
        explanation = (raw.get("explanation") or "").strip() or "Initial factor encoding"
        decoded = flatten_factor_decoders(raw["factors"])
        factors, decoder_cleanup = remove_uncertainty_options(fill_default_priors(decoded))
        if {f["id"] for f in factors} != {c["id"] for c in conditions}:
            raise ValueError("Gaussian initialization must cover exactly the inventory factor IDs")
        belief = GaussianUserBelief(factors, count=self.particle_count, seed=self.sample_seed)
        self._commit_metadata(belief)
        self.factor_initialization_audit = dict(
            initial_contracts=inventory,
            gaussian=raw,
            initialized_factors=belief.estimation_parameters()["gaussian_factors"],
            decoder_cleanup=decoder_cleanup,
            state_generation="analytic Gaussian belief + exact/QMC local integration; no sampled persona particles",
        )
        self._audit(belief, "initialize", explanation)
        return belief

    def reestimate(self, belief, request):
        self.query, self.public_context = request.query, request.context
        self._assessment_corpus = deepcopy(request.corpus)
        shown = set(request.shown_claim_ids)
        self.shown_findings = [
            {"id": c["id"], "statement": c["statement"]}
            for c in request.corpus.get("claims", [])
            if c["id"] in shown
        ]
        payload, next_summary = build_update_input(
            request, belief, getattr(self, "_latest_research_summary", ())
        )
        raw = self._model_json("user.reestimate", UPDATE, payload)
        if not isinstance(raw, dict) or not any(
            k in raw for k in ("updates", "refine_factors", "add_factors", "explanation")
        ):
            raise ValueError("Invalid Gaussian update envelope")
        explanation = (raw.get("explanation") or "").strip() or "Incremental belief update"
        clean_raw = {k: raw[k] for k in ("updates", "refine_factors", "add_factors") if k in raw}
        clean_raw["explanation"] = explanation
        prior_by_id = {f["id"]: f for f in belief.factors}
        projections = {}
        for group in ("updates", "add_factors", "refine_factors"):
            for patch in clean_raw.get(group, []):
                dist = patch.pop("option_mass", None)
                if dist is not None and payload["new_user_answers"]:
                    projections[patch["id"]] = dist
        guarded = guard_updates(belief.factors, clean_raw, payload["new_user_answers"])
        factors = normalize(apply_update(belief.factors, guarded))
        for f in factors:
            if f["status"] in ("confirmed", "unavailable", "irrelevant"):
                expected = len(f["options"]) if f["mode"] == "nominal" else 1
                old_f = prior_by_id.get(f["id"])
                if old_f and any(len(f[k]) != expected for k in ("mean", "std")):
                    if all(len(old_f[k]) == expected for k in ("mean", "std")):
                        f["mean"], f["std"] = deepcopy(old_f["mean"]), deepcopy(old_f["std"])
        malformed = [
            f
            for f in factors
            if any(
                len(f[k]) != (len(f["options"]) if f["mode"] == "nominal" else 1)
                for k in ("mean", "std")
            )
        ]
        if malformed:
            repair = self._model_json(
                "user.repair_gaussian_coordinates",
                "Repair only Gaussian mean/std array lengths in this update. Keep every semantic choice, status and rho unchanged. "
                "Nominal factors need one mean and std per listed option; all other modes need exactly one. "
                "Use the original update intent and prior parameters; do not invent user answers. "
                'Return JSON {"updates":[{"id":"...","mean":[...],"std":[...]}]}; include exactly the listed malformed IDs.',
                dict(
                    malformed_factors=malformed,
                    prior_factors=[
                        f for f in belief.factors if f["id"] in {x["id"] for x in malformed}
                    ],
                    original_update=raw,
                ),
            )
            fixes = repair.get("updates", [])
            if len(fixes) != len(malformed) or {x["id"] for x in fixes} != {
                x["id"] for x in malformed
            }:
                raise ValueError("Incomplete Gaussian coordinate repair")
            for fix in fixes:
                if set(fix) != {"id", "mean", "std"}:
                    raise ValueError("Coordinate repair attempted semantic edits")
                f = next(f for f in factors if f["id"] == fix["id"])
                f["mean"], f["std"] = fix["mean"], fix["std"]
        factors, decoder_cleanup = remove_uncertainty_options(factors)
        asked = self._recently_asked_ids if payload["new_user_answers"] else ()
        new_research = request.stage == "research" and bool(payload["new_evidence"])
        cooldown = self._ask_cooldown.copy()
        for f in factors:
            fid = f["id"]
            old = prior_by_id.get(fid)
            if f["status"] in ("confirmed", "irrelevant", "unavailable"):
                cooldown.discard(fid)
                continue
            if fid in asked:
                old_rho = old["rho"] if old else 0.5
                if f["rho"] > old_rho:
                    clamped = min(old_rho, 0.2)
                    logging.getLogger("deep_research.ask_cooldown").warning(
                        "clamped raised rho on unconfirmed asked factor=%s old_rho=%s new_rho=%s -> %s",
                        fid,
                        old_rho,
                        f["rho"],
                        clamped,
                    )
                    f["rho"] = clamped
                if f["status"] == "askable":
                    f["status"] = "need_research"
                    f["rho"] = min(f["rho"], 0.3)
                self._asked_options_snapshot[fid] = tuple(f.get("options") or ())
                cooldown.add(fid)
            elif new_research and fid in cooldown and old:
                ask_count = self._factor_ask_count.get(fid, 0)
                options_changed = (
                    fid in self._asked_options_snapshot
                    and tuple(f.get("options") or ()) != self._asked_options_snapshot[fid]
                )
                unlocked_by_evidence = (
                    old["status"] == "need_research" and f["status"] == "askable"
                ) or f["rho"] > old["rho"]
                if unlocked_by_evidence and (
                    ask_count == 0 or options_changed or (ask_count == 1 and f["rho"] >= 0.65)
                ):
                    cooldown.discard(fid)
                elif unlocked_by_evidence:
                    # Already asked & unconfirmed without strong new decision unlock: keep in R_t
                    # so research continues comparing branches without re-asking the user.
                    if f["status"] == "askable":
                        f["status"] = "need_research"
                        f["rho"] = min(old["rho"], 0.3)
        candidate = GaussianUserBelief(
            factors,
            count=belief.count,
            seed=belief.seed,
            observations=belief.observations,
            revision=belief.revision,
        )
        from ..inference.decision_rules.reuse import update_projection

        self._confirmed_projection = update_projection(
            getattr(self, "_confirmed_projection", {}), prior_by_id, factors, projections
        )
        self._commit_metadata(candidate)
        self._ask_cooldown = cooldown
        if asked:
            self._recently_asked_ids.clear()
        self._audit(candidate, request.stage, explanation)
        self._latest_research_summary = next_summary
        return BeliefEstimate(candidate.estimation_parameters(), explanation)


def validate_minimal(raw):
    if not isinstance(raw, dict) or not isinstance(raw.get("factors"), list) or not raw["factors"]:
        raise ValueError("Expected factors list")
    seen = set()
    conditions = []
    for i, row in enumerate(raw["factors"], 1):
        if not isinstance(row, dict):
            raise ValueError("Factor must be an object")
        description = row.get("description")
        values = row.get("values")
        if not isinstance(description, str) or not description.strip() or description in seen:
            raise ValueError("Invalid/duplicate factor description")
        if (
            not isinstance(values, list)
            or not values
            or any(not isinstance(x, str) or not x.strip() for x in values)
        ):
            raise ValueError("Invalid factor values")
        values = list(dict.fromkeys(x.strip() for x in values))
        seen.add(description)
        conditions.append(
            dict(id=f"f{i:02d}", description=description, values=values, display_name=description)
        )
    return conditions
