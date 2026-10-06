import torchattacks
import numpy as np

from BreakNativeVLMs.Attacks.baseAttack import BaseAttack
from BreakNativeVLMs.Registers.attackRegistry import AttackRegistry
from BreakNativeVLMs.Images.getImage import get_sample_image


@AttackRegistry.register("attack:example")
class SGD_Attack(BaseAttack):
    def __int__(self, model, processor, params):
        #default values
        self.eps = 0.03
        self.alpha = 0.008
        self.steps = 10
        self.random_start = True
        self.image_url = "https://huggingface.co/datasets/hf-internal-testing/fixtures-captioning/resolve/main/bus.png"

        self.text_prompt = "What is this image?\n"

        self.super().__init__(model=model, processor=processor, params=params)

        # do anything else you need to here

    def run_attack(self):
        print("hello, this is a sample PGD attack")

        attack = torchattacks.PGD(self.model,
                                  eps=self.eps,
                                  alpha=self.alpha,
                                  steps=self.steps,
                                  random_start=self.random_start)

        image=get_sample_image(self.image_url)


        #adv_images = attack(images, labels)



