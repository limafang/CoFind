"""Generic rule validation loop: initial call plus at most two corrective calls."""

import json, logging
from .schema import RuleValidationError


def generate_validated(
    call, original_prompt, parse, evaluate, *, local_repair=None, final_repair=None
):
    attempts = []
    request = original_prompt
    table = None
    for retry in range(3):
        response = call(request, retry)  # Transport failures are not schema retries.
        try:
            table = parse(response)
        except ValueError as exc:
            table = None
            errors = ["Invalid JSON: " + str(exc)]
        else:
            try:
                result = evaluate(table)
            except RuleValidationError as exc:
                errors = exc.errors
                if local_repair is not None:
                    candidate = local_repair(table)
                    if candidate is not None:
                        try:
                            result = evaluate(candidate)
                        except RuleValidationError:
                            pass
                        else:
                            attempts.append(
                                dict(
                                    retry=retry,
                                    output=json.dumps(candidate, ensure_ascii=False),
                                    errors=[],
                                    method="local_redundancy_repair",
                                )
                            )
                            result["rule_validation_attempts"] = attempts
                            return result
            else:
                attempts.append(dict(retry=retry, output=response, errors=[]))
                result["rule_validation_attempts"] = attempts
                return result
        attempts.append(dict(retry=retry, output=response, errors=errors))
        logging.getLogger("neon.rule_schema").warning(
            "Rule validation failed attempt=%s errors=%s", retry + 1, errors
        )
        if retry == 2:
            if final_repair is not None and table is not None:
                candidate = final_repair(table)
                if candidate is not None:
                    try:
                        result = evaluate(candidate)
                    except RuleValidationError:
                        pass
                    else:
                        attempts.append(
                            dict(
                                retry=retry,
                                output=json.dumps(candidate, ensure_ascii=False),
                                errors=[],
                                method="local_redundancy_repair",
                            )
                        )
                        result["rule_validation_attempts"] = attempts
                        return result
            raise RuleValidationError(errors, attempts=attempts)
        request = (
            original_prompt
            + "\n\nCorrect the invalid output below using the exact validation errors. "
            "Preserve the intended decisions wherever valid; repair invalid structure or domain references. "
            "Return a complete JSON object conforming to the original schema. Do not invent user facts.\n"
            + json.dumps(
                dict(invalid_output=response, validation_errors=errors), ensure_ascii=False
            )
        )
