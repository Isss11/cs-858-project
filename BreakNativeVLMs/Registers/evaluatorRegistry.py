from __future__ import annotations


class EvaluatorRegistry:

    registry = {}

    @classmethod
    def register(cls, name: str | None = None):
        def decorator(evaluator):
            cls.registry[name or evaluator.__name__.lower()] = evaluator
            return evaluator

        return decorator

    @classmethod
    def get_evaluator(cls, name: str):
        try:
            return cls.registry[name]
        except KeyError as exc:
            raise ValueError(f"The name {name} is not in the evaluator registry") from exc
