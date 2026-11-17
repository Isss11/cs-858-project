
from __future__ import annotations


class AttackRegistry:

    registry = {}

    @classmethod
    def register(self, name: str | None = None):
        def decorator(attack):
            nonlocal name
            if name is None:
                name = attack.__name__.lower()
            self.registry[name] = attack
            return attack

        return decorator

    @classmethod
    def get_attack(self, name: str):
        try:
            return self.registry[name]
        except Exception as e:
            raise ValueError(f"The name {name} is not in the attack registry") from e
