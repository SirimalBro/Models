class EvaluationError(Exception):
    """An input is missing, malformed or inconsistent."""


class GoldenSetError(EvaluationError):
    """A rule that protects the golden jobs would be broken."""
