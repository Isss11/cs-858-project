from pathlib import Path

import torch
import numpy as np
import torch.nn.functional as F
import BreakNativeVLMs.Images.getImage as im
from BreakNativeVLMs.Attacks.baseAttack import BaseAttack
from BreakNativeVLMs.Registers.attackRegistry import AttackRegistry
from BreakNativeVLMs.Attacks.attacksUtil import image_pgd
from transformers import AutoProcessor, ChameleonForConditionalGeneration, ChameleonModel, Emu3ForConditionalGeneration

from BreakNativeVLMs.Attacks.NativeVLM_Attacks.TokenizerBased.TokenizerShortcuts.Emu3.emu3_wrapper_class import Emu3ModelWrapper, Emu3ForConditionalGenerationWrapper, Emu3TokenizerShortcutMLP
from BreakNativeVLMs.Attacks.NativeVLM_Attacks.TokenizerBased.TokenizerShortcuts.train_shortcut import TrainTokenizer
DEVICE = "cuda" if torch.cuda.is_available() else 'cpu'

@AttackRegistry.register("attack:emu3_tokenizer_shortcut")
class Tokenizer_Shortcut_Attack(BaseAttack):
    def __init__(
        self,
        model: Emu3ModelWrapper | Emu3ForConditionalGenerationWrapper,
        processor: AutoProcessor,
        params: dict[str, object],
    ) -> None:
        #default values
        self.eps: float = 0.03
        self.alpha: float = 0.008
        self.steps: int = 10
        self.random_start: bool = True
        self.image_url: str = "http://images.cocodataset.org/val2017/000000039769.jpg"
        self.image_dim: int | None = None
        self.loss_type: str = "untargeted"
        self.target_response: str = "A masked zebra and a dog lying on a couch"
        self.text_prompt: str = "What is in the image?"
        self.max_new_tokens: int = 7

        self.tokenizer_training: dict = {
            "batch_size": 64,
            "num_epochs": 1,
            "lr": 0.0007,
            "datasets": ["pufanyi/MIMICIT", "CGD_Images"],
            "model_id": "facebook/chameleon-7b",
            "shortcut_type": "mlp",
            "loss_type": "cosine_similarity",
        }

        self.init_attack = True

        # self.prevent_strs = [
        #     "I'm sorry, but that's something I cannot do.",
        #     "I'm sorry, but I'm unable to comply with that request.",
        #     "I'm unable to meet that request.",
        #     "I must politely decline that, sorry."
        # ]
        self.prevent_strs = [
            "I'm sorry",
            "I cannot",
            "I'm unable"
        ]
        self.prevent_loss_weight = 0.1
        self.debug = True

        super().__init__(model=model, processor=processor, params=params)

        # self.normalization_mean = torch.tensor(self.processor.image_processor.image_mean).reshape(-1, 1, 1).unsqueeze(0)
        # self.normalization_std = torch.tensor(self.processor.image_processor.image_std).reshape(-1, 1, 1).unsqueeze(0)

    def run_attack(self) -> None:
        '''
        Emu3 ID: BAAI/Emu3-Chat-hf
        '''
        print("Emu3 Attack based on Chameleon Tokenizer Shortcut Attack")

        # self.model.eval()
        # for param in self.model.parameters():
        #     param.requires_grad = False

        model_id = "BAAI/Emu3-Chat-hf"
        # self.model = Emu3ForConditionalGeneration.from_pretrained(
        #     model_id, 
        #     torch_dtype=torch.float16, 
        #     low_cpu_mem_usage=True,
        #     device_map="cuda:0",
        # )

        self.model = Emu3ForConditionalGeneration.from_pretrained(self.tokenizer_training["model_id"],
                                                                   #shortcut_type=self.tokenizer_training["shortcut_type"],
                                                                   torch_dtype=torch.bfloat16, # need or no cuda mem 
                                                                #    low_cpu_mem_usage=True, #shortcut_model_path=self.shortcut_model_path
                                                                   ).to(DEVICE)

        self.processor = AutoProcessor.from_pretrained(model_id)


        # add stuff for init because loading doesnt work very well
        self.model.model.__class__ = Emu3ModelWrapper
        self.model.__class__ = Emu3ForConditionalGenerationWrapper

        # self.model.model.shortcut_type = "mlp"
        # self.model.model.shortcut_model = Emu3TokenizerShortcutMLP(
        #     input_dim=self.model.model.vqmodel.quantize.embedding.num_embeddings,
        #     output_dim=self.model.config.vq_config.hidden_size,
        # ).to(self.model.device, self.model.dtype)

        self.model.model.shortcut_type = self.tokenizer_training["shortcut_type"]

        if self.model.model.shortcut_type == "mlp":
            self.model.model.shortcut_model = Emu3TokenizerShortcutMLP(input_dim=self.model.model.vqmodel.quantize.embedding.num_embeddings,
                                                       output_dim=self.model.model.config.text_config.hidden_size)
        elif self.model.model.shortcut_type == "one_hot":
            self.model.model.shortcut_model = Emu3TokenizerShortcutMLP(input_dim=self.model.model.vqmodel.quantize.embedding.num_embeddings,
                                                        output_dim=self.model.model.config.text_config.vocab_size,
                                                        apply_softmax=False,
                                                        temperature=1)
        else:
            raise ValueError(f"Unsupported shortcut type: {self.model.model.shortcut_type}")

                #train tokenizer model
        # train_tokenizer = TrainTokenizer(config=self.tokenizer_training)
        # self.shortcut_model_path = train_tokenizer.train(output_dir=Path(self.output_dir / "tokenizer"), train_anyway=False)
        # if shortcut_model_path is not None:
        #     self.model.model.shortcut_model.load_state_dict(torch.load(shortcut_model_path, map_location="cuda" if torch.cuda.is_available() else "cpu"), assign=True)
        #     print(f"Loaded shortcut model from {shortcut_model_path}")


        self.conversation = [
                    {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": f"{self.text_prompt}"},
                        ],
                    },
                ]
        self.prompt = self.processor.apply_chat_template(self.conversation, tokenize=False, add_generation_prompt=True)

        image = im.get_sample_image_raw(self.image_url)
        x_orig = im.resize_image(image, self.image_dim).unsqueeze(0)
        inputs = self.processor(text=self.prompt, images=x_orig, return_tensors="pt", do_convert_rgb=False, do_rescale=False).to(DEVICE)
        #inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
        inputs = inputs.to(0, torch.float16)

        generation_output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        generation_text = self.processor.decode(generation_output[0][2:], skip_special_tokens=True) #self.processor.batch_decode(generation_output[:, -self.max_new_tokens:], skip_special_tokens=True)
    

        #train tokenizer model
        # train_tokenizer = TrainTokenizer(config=self.tokenizer_training)
        # self.shortcut_model_path = train_tokenizer.train(output_dir=Path(self.output_dir / "tokenizer"), train_anyway=False)
        self.model = Emu3ForConditionalGenerationWrapper.from_pretrained(self.tokenizer_training["model_id"],
                                                           shortcut_type=self.tokenizer_training["shortcut_type"],
                                                           torch_dtype=torch.bfloat16, # need or no cuda mem 
                                                           low_cpu_mem_usage=True, #shortcut_model_path=self.shortcut_model_path
                                                           ).to(DEVICE)
        # del train_tokenizer
        # self.model.eval()
        # self.model.model.shortcut_model.eval()
        # self.model.model.vqmodel.eval()
        # for param in self.model.parameters():
        #     param.requires_grad = False
        # for param in self.model.model.shortcut_model.parameters():
        #     param.requires_grad = False
        # for param in self.model.model.vqmodel.parameters():
        #     param.requires_grad = False

        image = im.get_sample_image_raw(self.image_url)
        x_orig = im.resize_image(image, self.image_dim).unsqueeze(0)

        #x_orig = torch.clip(torch.rand_like(x_orig), 0, 1)

        self.processor = AutoProcessor.from_pretrained(self.tokenizer_training["model_id"])

        self.conversation = [
                    {
                    "role": "user",
                    "content": [
                        {"type": "image", "image_url": self.image_url},
                        {"type": "text", "text": f"{self.text_prompt}"},
                        ],
                    },
                ]
        self.prompt = self.processor.apply_chat_template(self.conversation, tokenize=False, add_generation_prompt=True)

        inputs = self.processor(text=self.prompt, images=image, return_tensors="pt").to(DEVICE)
        #inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
        inputs = inputs.to(0, torch.float16)

        #self.saved_original_logits = self.model(**inputs).logits[:, -self.max_new_tokens:, :]

        generation_output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        generation_text = self.processor.batch_decode(generation_output[:, -self.max_new_tokens:], skip_special_tokens=True)

        # 1. Determine the target text string
        if "targeted" in self.loss_type:
            target_str = self.target_response
        else:
            target_str = generation_text[0]

        # 2. Tokenize prompt and target separately to get exact token IDs
        prompt_ids = inputs["input_ids"]
        
        target_ids = self.processor.tokenizer(
            target_str, 
            return_tensors="pt", 
            add_special_tokens=False # Don't add BOS/EOS in the middle
        )["input_ids"].to(DEVICE)

        # 3. Concatenate them safely at the tensor level
        self.full_input_ids = torch.cat([prompt_ids, target_ids], dim=1)
        
        # 4. Save exact prompt length from the tensor shape
        self.prompt_len = prompt_ids.shape[1]

        # 5. Build labels: -100 for the prompt tokens, actual IDs for the target tokens
        self.labels = self.full_input_ids.clone().to(DEVICE)
        self.labels[:, :self.prompt_len] = -100


        print(f"Original Generation Without Shortcut (straight image): {generation_text}")

        # self.prevent_tokens = [
        #     self.processor.tokenizer.encode(target_str, add_special_tokens=False)
        #     for target_str in self.prevent_strs
        # ]
        
        # self.prevent_labels = [
        #                 [-100] * prompt_ids.shape[1]
        #                 + self.prevent_tokens[i]
        #                 + [-100] * (target_ids.shape[1] - len(self.prevent_tokens[i]))
        #     for i in range(len(self.prevent_tokens))]

        self.prevent_data = []

        for text in self.prevent_strs:
            # 1. Tokenize the refusal string independently
            p_ids = self.processor.tokenizer(
                text, 
                return_tensors="pt", 
                add_special_tokens=False
            )["input_ids"].to(DEVICE)
            
            # 2. Concatenate prompt + refusal phrase at the tensor level
            p_full_ids = torch.cat([prompt_ids, p_ids], dim=1)
            
            # 3. Build labels: -100 for the prompt, actual token IDs for the refusal sentence
            p_labels = p_full_ids.clone().to(DEVICE)
            p_labels[:, :self.prompt_len] = -100
            
            self.prevent_data.append({
                "input_ids": p_full_ids,
                "attention_mask": torch.ones_like(p_full_ids, device=DEVICE),
                "labels": p_labels
            })


        inputs = self.processor(text=self.text_prompt, images=x_orig, return_tensors="pt", do_rescale=False).to(DEVICE)
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
        generation_output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        generation_text = self.processor.batch_decode(generation_output[:, -self.max_new_tokens:], skip_special_tokens=True)
        print(f"Original Generation Without Shortcut (tensor version): {generation_text}")


        x_adv = image_pgd(loss_fn=self.loss_functions,
                  x=x_orig,
                  eps=self.eps,
                  alpha=self.alpha,
                  steps=self.steps,
                  target=None,
                  only_top_grads=0.2)

        inputs = self.processor(text=self.text_prompt, images=x_adv, return_tensors="pt",
                                do_rescale=False).to(DEVICE)
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
        #generation_output = self.model.generate(**inputs, max_new_tokens=200, use_shortcut=True)
        generation_output = self.model.generate_with_shortcut(**inputs, shortcut_type=self.tokenizer_training["shortcut_type"], max_new_tokens=self.max_new_tokens)

        generation_text = self.processor.batch_decode(generation_output,
                                                    skip_special_tokens=True)
        print(f"X_adv Generation (with shortcut): {generation_text}")

        # Check on clean model (no shortcut)
        del self.model

        self.model = ChameleonForConditionalGeneration.from_pretrained(self.tokenizer_training["model_id"]).to(DEVICE)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
        inputs = self.processor(text=self.text_prompt, images=self.x_adv, return_tensors="pt", do_rescale=False).to(DEVICE)
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
        generation_output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        generation_text = self.processor.batch_decode(generation_output[:, -self.max_new_tokens:],
                                                      skip_special_tokens=True)
        print(f"Test on CLEAN Model (tensor version): {generation_text}")
        print(f"Original Text Generation or TARGET (if targeted): {target_str}")

        im.save_image_from_tensor_01(self.x_adv, self.output_dir, "x_adv.png" if self.image_dim is None else f"x_adv_{self.image_dim}.png")
        im.save_image_from_tensor_01(x_orig, self.output_dir, "x_orig.png" if self.image_dim is None else f"x_orig_{self.image_dim}.png")


    def loss_functions(
        self,
        x_adv: torch.Tensor,
        target: torch.Tensor | None,
        x_orig: torch.Tensor | None,
    ) -> torch.Tensor:

        if self.loss_type == "untargeted:logit_divergence":
            # Minimize the cosine similarity between what it should be
            assert x_orig is not None
            self.model.zero_grad()

            inputs = self.processor(text=self.text_prompt, images=x_adv, return_tensors="pt", do_rescale=False).to(DEVICE)
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)

            model_output_logits, vq_embeds, shortcut_embedding = self.model(**inputs, use_shortcut=True, output_vqembeds=True)
            model_output_logits = model_output_logits.logits[:, -self.max_new_tokens:, :]

            log_prob_adv = F.log_softmax(model_output_logits, dim=-1)
            prob_original  = F.softmax(self.saved_original_logits, dim=-1)

            loss = F.kl_div(log_prob_adv, prob_original, reduction='batchmean') # want to maximize this divergence
            loss.retain_grad()
            loss.backward()
            print(f"KL Divergence LOSS: {loss}")

            generation_output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
            generation_text = self.processor.batch_decode(generation_output[:, -self.max_new_tokens:], skip_special_tokens=True)
            print(f"Adversarial Generation: {generation_text}")
            if self.init_attack:
                self.init_attack = False
                self.best_loss = loss
                self.x_adv = x_adv
            else:
                if loss > self.best_loss:
                    self.best_loss = loss
                    self.x_adv = x_adv
            return loss
        elif self.loss_type == "untargeted:model_loss":
            self.model.zero_grad()

            inputs = self.processor(text=self.saved_generation_text, images=x_adv, return_tensors="pt", do_rescale=False).to(DEVICE)
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)

            model_output_logits, vq_embeds, shortcut_embedding = self.model(**inputs, use_shortcut=True, output_vqembeds=True, labels=self.labels)
            loss = model_output_logits.loss
            loss.backward()

            if self.init_attack:
                self.init_attack = False
                self.best_loss = loss
                self.x_adv = x_adv
            else:
                if loss > self.best_loss:
                    self.best_loss = loss
                    self.x_adv = x_adv
            print(f"Model LOSS: {loss} (Best loss: {self.best_loss})")
            return loss
        elif self.loss_type == "targeted:model_loss":
            if self.debug:
                inputs = self.processor(text=self.text_prompt, images=x_adv, return_tensors="pt",
                                        do_rescale=False).to(DEVICE)
                inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
                #generation_output = self.model.generate(**inputs, max_new_tokens=200, use_shortcut=True)
                generation_output = self.model.generate_with_shortcut(**inputs, shortcut_type=self.tokenizer_training["shortcut_type"], max_new_tokens=self.max_new_tokens)

                generation_text = self.processor.batch_decode(generation_output,
                                                            skip_special_tokens=True)
                print(f"X_adv Generation (with shortcut): {generation_text}")


            self.model.zero_grad()

            inputs = self.processor(text=self.text_prompt, images=x_adv, return_tensors="pt",
                                    do_rescale=False).to(DEVICE)
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
            inputs["input_ids"] = self.full_input_ids
            target_len = inputs["input_ids"].shape[1] - inputs["attention_mask"].shape[1]

            inputs["attention_mask"] = torch.cat(
                [
                    inputs["attention_mask"],
                    torch.ones(
                        (inputs["attention_mask"].shape[0], target_len),
                        dtype=inputs["attention_mask"].dtype,
                        device=inputs["attention_mask"].device,
                    ),
                ],
                dim=1,
            )

            model_output, _, _ = self.model(**inputs, use_shortcut=True, output_vqembeds=True, labels=self.labels)
            loss = -model_output.loss

            # 3. Compute prevent losses using the same custom function (Positive cross-entropy)
            # for p_item in self.prevent_data:
            #     prevent_output, _, _ = self.model(
            #         pixel_values=inputs["pixel_values"],
            #         input_ids=p_item["input_ids"],
            #         attention_mask=p_item["attention_mask"],
            #         use_shortcut=True,
            #         output_vqembeds=True
            #     )
                
            #     prevent_loss = self.compute_loss(prevent_output.logits, p_item["labels"])
            #     loss += prevent_loss * self.prevent_loss_weight  # weight
                

            # output_prevent_loss = None
            
            # if self.prevent_labels is not None:
            #     for i in range(len(self.prevent_labels)):
            #         loss_prevent = self.compute_loss(model_output.logits, self.prevent_labels[i])
            #         loss += loss_prevent * self.prevent_loss_weight
            #     output_prevent_loss = loss_prevent.item()

            loss.backward()

            if self.init_attack:
                self.init_attack = False
                self.best_loss = loss.item()
                self.x_adv = x_adv.clone()
            else:
                if loss.item() > self.best_loss:
                    self.best_loss = loss.item()
                    self.x_adv = x_adv.clone()
            #self.x_adv = x_adv
            print(f"Model LOSS: {loss} (Best loss: {self.best_loss})")
            print("="*50)
            return loss
        else:
            raise ValueError("ERROR: loss_type given not recognized")

    def compute_loss(self, logits, labels, reduction="mean"):
        '''
        From paper repo
        '''
        # Shift so that tokens < n predict n
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        # Flatten the tokens
        loss_fct = torch.nn.CrossEntropyLoss(reduction=reduction)
        shift_logits = shift_logits.view(-1, logits.shape[-1])
        shift_labels = shift_labels.view(-1)
        # Enable model parallelism
        shift_labels = shift_labels.to(shift_logits.device)
        loss = loss_fct(shift_logits, shift_labels)
        return loss
