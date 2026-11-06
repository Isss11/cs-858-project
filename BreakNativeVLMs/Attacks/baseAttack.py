from abc import ABC, abstractmethod


class BaseAttack(ABC):
    def __init__(
        self,
        model,
        processor,
        params: dict,
    ):
        super().__init__()

        self.model = model
        self.processor = processor
        self.params = params
        self.__dict__.update(params)

    @abstractmethod
    def run_attack(self):
        pass

    

    