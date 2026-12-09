"""A model-free adapter for attacks that only need image loading (e.g. attack:noise).

It resizes and center-crops like every other adapter (``ModelAdapter.image``) but loads no
weights and runs on the CPU, so the attack stage of a noise baseline needs no GPU. Pair it
with ``generate.models`` to have the real models answer the saved images.
"""

from BreakNativeVLMs.Registers.modelRegistry import ModelAdapter, ModelAdapterRegistry


@ModelAdapterRegistry.register("model:image_only")
class ImageOnlyAdapter(ModelAdapter):
    def __init__(self, config: dict):
        super().__init__(config)
        self.device = "cpu"
        self.image_dim = config.get("image_dim")

    def load_model(self):
        return None

    def predict(self, sample, image, generation_config):
        raise NotImplementedError("model:image_only cannot answer; list a real model under generate.models.")

    def predict_batch(self, samples, images, generation_config):
        raise NotImplementedError("model:image_only cannot answer; list a real model under generate.models.")
