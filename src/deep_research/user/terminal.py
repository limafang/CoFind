"""Human terminal interaction, replaceable with the LLM simulator channel."""

import sys
from .channel import BaseUserChannel


class TerminalUserChannel(BaseUserChannel):
    def show(self, claims):
        print("\n本轮研究证据（用于理解取舍）：", file=sys.stderr)
        for claim in claims:
            print("- " + claim["statement"], file=sys.stderr)
        return True

    def ask(self, question):
        try:
            return input("\n" + question + "\n（可直接回车暂不回答）> ").strip() or None
        except EOFError:
            return None
