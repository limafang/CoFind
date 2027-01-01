"""Typed structural preflight before the existing domain/coverage validator."""


class RuleValidationError(ValueError):
    def __init__(self, errors, attempts=None):
        self.errors = list(errors)
        self.attempts = attempts or []
        super().__init__("Rule validation: " + "; ".join(self.errors))


def _matrix_errors(decision, path, domains):
    deps, actions, matrix = decision["depends_on"], decision["actions"], decision["map"]
    if not 1 <= len(deps) <= 2:
        return [path + ".map requires one or two dependencies"]
    if not actions or any(not isinstance(action, str) or not action.strip() for action in actions):
        return [path + ".actions must be a non-empty list of strings"]
    if domains is not None:
        for fid in deps:
            if not domains.get(fid):
                return [f"{path}.depends_on has unknown, irrelevant, or empty domain for '{fid}'"]
    rows = len(domains[deps[0]]) if domains is not None else len(matrix)
    if len(deps) == 1:
        if not rows or len(matrix) != rows:
            return [f"{path}.map must have {rows} entries for {deps[0]} (got {len(matrix)})"]
    else:
        first = matrix[0] if matrix else None
        columns = (
            len(domains[deps[1]])
            if domains is not None
            else (len(first) if isinstance(first, list) else 0)
        )
        if (
            not rows
            or not columns
            or len(matrix) != rows
            or any(not isinstance(row, list) or len(row) != columns for row in matrix)
        ):
            got_cols = len(first) if isinstance(first, list) else "?"
            return [
                f"{path}.map must have dimensions {rows}×{columns} for {deps} (got {len(matrix)}×{got_cols})"
            ]
    cells = matrix if len(deps) == 1 else [cell for row in matrix for cell in row]
    for index, cell in enumerate(cells):
        if type(cell) is not int or not 0 <= cell < len(actions):
            coordinates = (
                f"[{index}]" if len(deps) == 1 else f"[{index // columns}][{index % columns}]"
            )
            return [
                f"{path}.map{coordinates} must be an integer action index in [0, {len(actions) - 1}] (got {cell!r})"
            ]
    return []


def structural_errors(table, domains=None):
    errors = []

    def require(obj, key, kind, path):
        if key not in obj:
            errors.append(f"{path} missing required field '{key}'")
            return False
        if type(obj[key]) is not kind:
            errors.append(f"{path}.{key} must be {kind.__name__}")
            return False
        return True

    if not isinstance(table, dict):
        return ["root must be an object"]
    if require(table, "decisions", list, "root"):
        for i, d in enumerate(table["decisions"]):
            path = f"decisions[{i}]"
            if not isinstance(d, dict):
                errors.append(path + " must be an object")
                continue
            if isinstance(d.get("id"), str):
                path = d["id"]
            for key, kind in [("id", str), ("name", str), ("depends_on", list), ("actions", list)]:
                require(d, key, kind, path)
            if "kind" in d and d["kind"] not in (
                "evidence_role",
                "next_research",
                "report_decision",
            ):
                errors.append(path + ".kind must be 'evidence_role' or 'next_research'")
            if isinstance(d.get("depends_on"), list) and any(
                type(x) is not str for x in d["depends_on"]
            ):
                errors.append(path + ".depends_on entries must be strings")
            deps = d.get("depends_on")
            if (
                isinstance(deps, list)
                and all(isinstance(x, str) for x in deps)
                and len(deps) != len(set(deps))
            ):
                errors.append(path + ".depends_on contains duplicate factor IDs")
            if "map" in d:
                if (
                    require(d, "map", list, path)
                    and isinstance(deps, list)
                    and all(isinstance(x, str) for x in deps)
                    and isinstance(d.get("actions"), list)
                ):
                    errors.extend(_matrix_errors(d, path, domains))
                continue
            require(d, "rules", list, path)
            require(d, "default_action", int, path)
            if isinstance(d.get("rules"), list):
                for j, r in enumerate(d["rules"]):
                    rp = f"{path}.rules[{j}]"
                    if not isinstance(r, dict):
                        errors.append(rp + " must be an object")
                        continue
                    require(r, "action", int, rp)
                    if require(r, "when", dict, rp) and any(
                        type(v) not in (int, str) for v in r["when"].values()
                    ):
                        errors.append(
                            rp
                            + ".when values must be 0-based integer indices or exact domain strings"
                        )
    if "excluded_factors" in table and require(table, "excluded_factors", list, "root"):
        for i, item in enumerate(table["excluded_factors"]):
            path = f"excluded_factors[{i}]"
            if not isinstance(item, dict):
                errors.append(path + " must be an object")
                continue
            require(item, "factor_id", str, path)
            require(item, "reason", str, path)
    return errors
