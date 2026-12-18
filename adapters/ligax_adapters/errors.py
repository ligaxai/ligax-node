"""The one way a conversion fails: a code and a message of ours, never text from the adapter, the base or a library."""

from __future__ import annotations

# bad_input      the folder is not the form it was said to be, or is broken
# base_mismatch  the adapter was not made for this base
# unsupported    an adapter this converter will not carry over exactly (DoRA, rsLoRA, extra modules, MoE…)
# check_failed   the converted adapter does not answer as the original (R6a.4)
# failed         anything else
CODES = ("bad_input", "base_mismatch", "unsupported", "check_failed", "failed")


class ConvertError(Exception):
    def __init__(self, code: str, message: str) -> None:
        assert code in CODES
        super().__init__(message)
        self.code, self.message = code, message
