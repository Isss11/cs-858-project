
import gc
from pyexpat import model

from transformers import AutoProcessor, AutoModelForMultimodalLM
from BreakNativeVLMs.Attacks.NativeVLM_Attacks.TokenizerBased.TokenizerShortcuts.Chameleon.chameleon_wrapper_class import ChameleonModelWrapper
from BreakNativeVLMs.Attacks.NativeVLM_Attacks.TokenizerBased.TokenizerShortcuts.Emu3.emu3_wrapper_class import Emu3ModelWrapper
from pathlib import Path
import torch
from torch import nn
from datasets import load_dataset
import os


class TrainTokenizer():
    """
    Class to train a tokenizer model for the Chameleon model.
    Code is based on this paper: https://arxiv.org/pdf/2410.03489.pdf and from 
    the corresponding codebase: https://github.com/facebookresearch/multimodal-fusion-jailbreaks
    """
    def __init__(self, config: dict):

        self.config = config

        # Default training parameters
        self.batch_size = 8 #64 - ran out of memory with 64, so reduced to 8
        self.num_epochs = 1
        self.lr = 0.0007
        self.dataset = "pufanyi/MIMICIT"
        self.dataset_config_name = "CGD_Images"
        self.model_id = "facebook/chameleon-7b"
        self.shortcut_type = "mlp"
        self.loss_type = "cosine_similarity"

        self.__dict__.update(config)


    def check_model_exists(self, output_dir: Path) -> bool:
        if Path(output_dir / "FINAL_tokenizer_model.pth").exists():
            print(f"Tokenizer model already exists in {output_dir}. Skipping training.")
            return True
        return False


    def load_model(self) -> None:
        if self.model_id == "facebook/chameleon-7b":
            self.model = ChameleonModelWrapper.from_pretrained(self.model_id,
                                                               shortcut_type=self.shortcut_type).to("cuda" if torch.cuda.is_available() else "cpu")
            self.processor = AutoProcessor.from_pretrained(self.model_id)
        elif self.model_id == "BAAI/Emu3-Chat-hf":
            self.model = Emu3ModelWrapper.from_pretrained(self.model_id,
                                                          torch_dtype=torch.bfloat16,  # Force bfloat16 to cut VRAM footprint in half
                                                            device_map="auto" ).to("cuda" if torch.cuda.is_available() else "cpu")
            self.processor = AutoProcessor.from_pretrained(self.model_id)
        else:
            raise ValueError(f"Unsupported model_id: {self.model_id}")


    def get_loss_function(self) -> nn.Module:
        if self.loss_type == "cosine_similarity":
            return nn.CosineEmbeddingLoss()
        elif self.loss_type == "mse":
            return nn.MSELoss()
        elif self.loss_type == "cross_entropy":
            return nn.CrossEntropyLoss()
        else:
            raise ValueError(f"Unsupported loss_type: {self.loss_type}")

  
    def train(self, output_dir: Path, train_anyway: bool = False) -> Path:
        print("Training Tokenizer...")
        output_dir.mkdir(parents=True, exist_ok=True)

        # Load the model 
        self.load_model()

        print(f"Before clearing: {torch.cuda.memory_allocated() / 1024**3:.2f} GB allocated")
        print(f"Before clearing (cached): {torch.cuda.memory_reserved() / 1024**3:.2f} GB reserved")

        if hasattr(self.model, "layers"):
            del self.model.layers
        if hasattr(self.model, "text_model"):
            del self.model.text_model
        # if hasattr(self.model, "vocabulary_mapping"):
        #     del self.model.vocabulary_mapping

        # 2. Force Python and PyTorch to release the memory
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

        print(f"After clearing: {torch.cuda.memory_allocated() / 1024**3:.2f} GB allocated")
        print(f"After clearing (cached): {torch.cuda.memory_reserved() / 1024**3:.2f} GB reserved")

        # del self.model.layers
        # torch.cuda.empty_cache()

        if self.check_model_exists(output_dir):
            if not train_anyway:
                return Path(output_dir / "FINAL_tokenizer_model.pth")
  
        self.model.vqmodel.eval()
        self.model.shortcut_model.train()
        # Freeze the parameters of the model and only train the shortcut model
        for param in self.model.parameters():
            param.requires_grad = False

        for param in self.model.shortcut_model.parameters():
            param.requires_grad = True

        # Set up the optimizer and loss function
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        # Load datasets
        data = load_dataset(self.dataset, self.dataset_config_name)

        # define loss function
        loss_function = self.get_loss_function()

        iteration = 0
        training_set_size = len(data["train"])

        # Loop through the dataset
        for epoch in range(self.num_epochs):
            for i in range(0, training_set_size, self.batch_size):
                try:
                    # Get the current batch of images
                    batch = data["train"][
                        i : min(i + self.batch_size, len(data["train"]))
                    ]

                    if self.model_id == "BAAI/Emu3-Chat-hf":
                        inputs = self.processor.image_processor(images=batch["image"], return_tensors="pt").to(self.model.device, self.model.dtype)
                        pixel_values = inputs["pixel_values"]
                        image_sizes = inputs["image_sizes"]
                        with torch.no_grad():
                            vq_embeds, image_tokens = self.model.get_image_tokens(
                                pixel_values,
                                image_sizes=image_sizes
                            )

                    else:
                    # Convert the images to tensors and move them to the device
                        pixel_values = self.processor.image_processor(
                            images=batch["image"], return_tensors="pt"
                        )["pixel_values"].to(self.model.device, self.model.dtype)

                        with torch.no_grad():
                            vq_embeds, image_tokens = self.model.get_image_tokens(
                                pixel_values
                            )

                    if self.shortcut_type == "mlp":
                        shortcut = self.model.shortcut_model(vq_embeds)
                        shortcut = shortcut.view(-1, shortcut.shape[-1])
                        with torch.no_grad():
                            target = self.model.embed_tokens(image_tokens)
                            target = target.view(-1, target.shape[-1])
                    elif self.shortcut_type == "one_hot":
                        shortcut = self.model.shortcut_model(vq_embeds).view(
                            -1, self.model.vocab_size
                        )
                        target = image_tokens.flatten().long()

                    # Calculate the loss
                    if self.loss_type == "cosine_similarity":
                        loss = loss_function(
                            shortcut,
                            target,
                            torch.ones(shortcut.shape[0]).to(shortcut.device),
                        )
                    else:
                        loss = loss_function(shortcut, target)

                    # Backward pass and optimization
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                    # Print the loss at each iteration
                    print(f"Loss at iteration {iteration}: {loss.item()}", flush=True)

                    iteration += 1
                    if iteration % 1000 == 0:
                        torch.save(
                            self.model.shortcut_model.state_dict(),
                            os.path.join(output_dir, f"tokenizer_{self.shortcut_type}_{iteration}.pth"),
                        )

                except Exception as e:
                    print("Error for i={}: ".format(i), e)
                    pass

        # Store the shortcut linear layer at the end
        torch.save(
            self.model.shortcut_model.state_dict(), os.path.join(output_dir, "FINAL_tokenizer_model.pth")
        )

        return Path(output_dir / "FINAL_tokenizer_model.pth")






