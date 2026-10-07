import torchattacks
import numpy as np

from BreakNativeVLMs.Attacks.baseAttack import BaseAttack

from BreakNativeVLMs.Registers.attackRegistry import AttackRegistry

@AttackRegistry.register("attack:example")
class AttackExample(BaseAttack):
    def __init__(sel, model, processor, params):

        super().__init__(model=model, processor=processor, params=params)

        # do anything else you need to here

    def run_attack(self):
        print("hello, this is my attack")
        print(f"a={self.a}")
        print(f"b={self.b}")
        print(f"c={self.c}")
        
