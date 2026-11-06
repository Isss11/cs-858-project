
from __future__ import annotations


class ModelRegistry:

    registry = {}

    @classmethod
    def register(self, name: str | None = None):
        def decorator(model):
            nonlocal name
            if name is None:
                name = model.__name__.lower()
            self.registry[name] = model
            return model

        return decorator

    @classmethod
    def get_model(self, name: str):
        try:
            return self.registry[name]
        except Exception as e:
            raise ValueError(f"The name {name} is not in the model registry") from e
