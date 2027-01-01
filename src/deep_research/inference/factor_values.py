"""Recognize explicit legacy missing-answer labels, not arbitrary user semantics.

The updater should represent substantive conditional alternatives. This conservative
fallback prevents a common missing-answer marker from identifying a whole joint state.
It does not classify genuine preferences such as keeping options open as missing.
"""

import re


def is_unresolved_placeholder(value):
    text = value.strip().casefold().rstrip(".!。！")
    return (
        text
        in {
            "unknown",
            "undecided",
            "unspecified",
            "unresolved",
            "not known",
            "not yet known",
            "not specified",
            "not yet specified",
            "not available",
            "not yet available",
            "i do not know",
            "i don't know",
            "尚未决定",
            "未决定",
            "不知道",
            "未知",
            "待确认",
        }
        or bool(re.fullmatch(r"(?:(?:other|mixed) or )?not (?:yet )?(?:decided|chosen)", text))
        or text.endswith(" not yet decided")
    )
