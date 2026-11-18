import torch
from transformers import AutoProcessor, AutoModelForMultimodalLM, ChameleonConfig, ChameleonModel, ChameleonForConditionalGeneration, DynamicCache
from transformers.cache_utils import Cache
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_outputs import BaseModelOutputWithPast, BaseModelOutputWithPooling, CausalLMOutputWithPast
from transformers.utils import add_start_docstrings_to_model_forward, logging, replace_return_docstrings
from transformers.masking_utils import create_causal_mask
from torch import nn, Tensor
from torch.nn import CrossEntropyLoss
from typing import Optional, Tuple, Union, Unpack

logger = logging.get_logger(__name__)

'''
Note that shortcut code is inspired by: https://github.com/javirandor/transformers
'''

class TokenizerShortcutMLP(nn.Module):
    def __init__(self,
                 input_dim: int,
                 output_dim: int,
                 hidden_dim: int = 1024,
                 apply_softmax: bool = False,
                 temperature: int = 1):

        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.temperature = temperature
        self.apply_softmax = apply_softmax


        self.mlp = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.output_dim)
        )

        print(f"TEMP: {self.temperature}")

    def _softmax_with_temperature(self, logits):
        """
        Apply the softmax function with temperature on the input logits.
        Parameters:
        - logits (torch.Tensor): The input logits.
        - temperature (float): The temperature parameter to scale the logits.
        Returns:
        - torch.Tensor: The softmax probabilities.
        """
        return torch.nn.functional.softmax(logits / self.temperature, dim=-1)
    
    def forward(self, x):
        embedding = self.mlp(x)
        if self.apply_softmax:
            return self._softmax_with_temperature(embedding)
        return embedding
    
    # def forward(self, x):
    #     return self.mlp(x)

    def to(self, device=None, dtype=None):
        # Move each layer of the model to the specified device
        if device is not None:
            for param in self.model.parameters():
                param.data = param.data.to(device)
            self.device = device

        # Convert the model's parameters to the specified dtype
        if dtype is not None:
            for param in self.model.parameters():
                param.data = param.data.to(dtype)

        return self


# class TokenizerShortcutOneHot(nn.Module):
#     def __init__(self,
#                  input_dim: int,
#                  output_dim: int,
#                  temperature: int = 1):

#         super().__init__()

#         self.input_dim = input_dim
#         self.output_dim = output_dim
#         self.temperature = 1

#         self.model = nn.Linear(input_dim, output_dim)

#         self.temperature = temperature

#     def _softmax_with_temperature(self, logits):
#         """
#         Apply the softmax function with temperature on the input logits.
#         Parameters:
#         - logits (torch.Tensor): The input logits.
#         - temperature (float): The temperature parameter to scale the logits.
#         Returns:
#         - torch.Tensor: The softmax probabilities.
#         """
#         return torch.nn.functional.softmax(logits / self.temperature, dim=-1)
    
#     def forward(self, x):
#         embedding = self.model(x)
#         return self._softmax_with_temperature(embedding)

#     def to(self, device=None, dtype=None):
#         # Move each layer of the model to the specified device
#         if device is not None:
#             for param in self.model.parameters():
#                 param.data = param.data.to(device)
#             self.device = device

#         # Convert the model's parameters to the specified dtype
#         if dtype is not None:
#             for param in self.model.parameters():
#                 param.data = param.data.to(dtype)

#         return self
    
class ChameleonModelWrapper(ChameleonModel):
    def __init__(self, config: ChameleonConfig, shortcut_type: str = "mlp", shortcut_model_path: str | None = None,
                 temperature: int =6, **kwargs):
        super().__init__(config)
        self.shortcut_type = shortcut_type

        if self.shortcut_type == "mlp":
            self.shortcut_model = TokenizerShortcutMLP(input_dim=self.vqmodel.quantize.embedding_dim,
                                                       output_dim=config.hidden_size)
        elif self.shortcut_type == "one_hot":
            self.shortcut_model = TokenizerShortcutMLP(input_dim=self.vqmodel.quantize.embedding_dim,
                                                        output_dim=config.vocab_size,
                                                        apply_softmax=False,
                                                        temperature=temperature)
        else:
            raise ValueError(f"Unsupported shortcut type: {self.shortcut_type}")

        if shortcut_model_path is not None:
            self.shortcut_model.load_state_dict(torch.load(shortcut_model_path, map_location="cuda" if torch.cuda.is_available() else "cpu"), assign=True)
            print(f"Loaded shortcut model from {shortcut_model_path}")

    def get_image_tokens(self, pixel_values: torch.FloatTensor):
        """
        Tokenizes images into discrete tokens with VQGAN module. Converts
        obtained image tokens into BPE tokens and wraps with "boi" and "eoi"
        special tokens.

        Args:
            pixel_values (`torch.FloatTensor` of shape `(batch_size, num_channels, image_size, image_size)):
                The tensors corresponding to the input images.
        """
        batch_size = pixel_values.shape[0]
        # here the only difference is that we return the embedding as well, so that we can use it for the shortcut
        outputs = self.vqmodel.encode(pixel_values, return_dict=True)
        embedding = outputs[0]
        image_toks = outputs[2]
        bpe_toks = self.vocabulary_mapping.convert_img2bpe(image_toks)
        bpe_toks = bpe_toks.view(batch_size, -1)
        return embedding.permute(0, 2, 3, 1).view(-1, 1024, self.vqmodel.quantize.embedding_dim), bpe_toks


    def get_image_features(
        self, pixel_values: torch.FloatTensor, **kwargs
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        pixel_values (`torch.FloatTensor` of shape `(batch_size, num_channels, image_size, image_size)`):
            The tensors corresponding to the input images.
        """
        batch_size = pixel_values.shape[0]
        vqmodel_outputs = self.vqmodel.encode(pixel_values, return_dict=True)
        embedding = vqmodel_outputs[0] # should still be the embedding (last_hidden_state)
        image_tokens = vqmodel_outputs[2] # should still be the image tokens (image_tokens)

        bpe_tokens = self.vocabulary_mapping.convert_img2bpe(image_tokens).view(batch_size, -1)
        vqmodel_outputs.pooler_output = self.get_input_embeddings()(bpe_tokens)
        return embedding.permute(0, 2, 3, 1).view(-1, 1024, self.vqmodel.quantize.embedding_dim), vqmodel_outputs
        
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
        # additional params for the shortcut model
        use_shortcut: bool = False,
        output_vqembeds: bool = False,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple | BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if pixel_values is not None and mm_encoder_outputs is not None:
            raise ValueError("You cannot specify both pixel_values and mm_encoder_outputs at the same time")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        mm_encoder_outputs = mm_encoder_outputs if mm_encoder_outputs is not None else {}
        if mm_encoder_outputs.get("image") is None and pixel_values is not None: # WAS AND!!!!!!!!!!!!!
            mm_encoder_outputs["embedding"], mm_encoder_outputs["image"] = self.get_image_features(pixel_values, return_dict=True)
        
        # added to avoid error with .generate() when pixel_values is None and mm_encoder_outputs is not
        if pixel_values is None and mm_encoder_outputs.get("image") is not None:
            mm_encoder_outputs["embedding"], mm_encoder_outputs["image"] = mm_encoder_outputs["image"][0], mm_encoder_outputs["image"][1]

        if mm_encoder_outputs.get("image") is not None:
            image_features = mm_encoder_outputs["image"].pooler_output
            special_image_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_features
            )
            inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features)

        # torch.jit.trace() doesn't support cache objects in the output
        if use_cache and past_key_values is None and not torch.jit.is_tracing():
            past_key_values = DynamicCache(config=self.config)

        # here we add the shortcut model if use_shortcut is True
        if (pixel_values is not None) and use_shortcut: # PROBLEM: in .generate we never get here because pixel_values is None
            if self.shortcut_type == "mlp":
                shortcut_embedding = self.shortcut_model(mm_encoder_outputs["embedding"])
            elif self.shortcut_type == "one_hot":
                shortcut_vocab = self.shortcut_model(mm_encoder_outputs["embedding"])
                # shortcut_vocab = self.softmax(shortcut_vocab)
                shortcut_embedding = shortcut_vocab.to(self.embed_tokens.weight.device) @ self.embed_tokens.weight
            else:
                raise ValueError(f"Unsupported shortcut type: {self.shortcut_type}")

            # # inputs_embeds[special_image_mask] = shortcut_embedding.to(inputs_embeds.device)
            # start_indices = torch.argmax(special_image_mask.int(), dim=1)
            # # Create a range tensor of size 1024
            # range_tensor = torch.arange(1024, device=inputs_embeds.device)
            # # Expand start_indices to match the range_tensor shape
            # expanded_start_indices = start_indices[:, None] + range_tensor[None, :]
            # # Use advanced indexing to set the values
            # inputs_embeds.scatter_(
            #     1,
            #     expanded_start_indices.expand(-1, -1, inputs_embeds.size(2)),
            #     shortcut_embedding.to(inputs_embeds.device),
            # )

            start_idx = torch.argmax(special_image_mask.int(), dim=1).item()
            inputs_embeds[:, start_idx : start_idx + shortcut_embedding.size(1), :] = shortcut_embedding.to(inputs_embeds.device)


        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        causal_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )

        # embed positions
        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids=position_ids)

        # decoder layers
        for decoder_layer in self.layers:
            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                **kwargs,
            )

            hidden_states = layer_outputs[0]

        hidden_states = self.norm(hidden_states)

        if use_shortcut and output_vqembeds:
            return (
                BaseModelOutputWithPast(
                    last_hidden_state=hidden_states,
                    past_key_values=past_key_values,
                ),
                mm_encoder_outputs["embedding"],
                shortcut_embedding,
            )

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )

class ChameleonForConditionalGenerationWrapper(ChameleonForConditionalGeneration):
    def __init__(self, config, shortcut_type: str = "mlp", shortcut_model_path = None, use_shortcut: bool = True, **kwargs):
        super().__init__(config, **kwargs)
        self.use_shortcut = use_shortcut
        self.model = ChameleonModelWrapper(config, shortcut_type=shortcut_type, shortcut_model_path=shortcut_model_path,
                                           use_shortcut=use_shortcut, **kwargs)

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
        # additional params for the shortcut model
        use_shortcut: bool = False,
        output_vqembeds: bool = False,
        **kwargs,
    ) -> tuple | CausalLMOutputWithPast:
        r"""
        Example:

        ```python
        >>> from transformers import ChameleonProcessor, ChameleonForConditionalGeneration
        >>> import torch
        >>> from huggingface_hub.utils import httpx
        >>> from io import BytesIO
        >>> from PIL import Image

        >>> model = ChameleonForConditionalGeneration.from_pretrained("facebook/chameleon-7b", dtype=torch.bfloat16)
        >>> processor = ChameleonProcessor.from_pretrained("facebook/chameleon-7b")

        >>> prompt = "I used to know a lot about constellations when I was younger, but as I grew older, I forgot most of what I knew. These are the only two constellations that I really remember now.<image><image>I would like for you to tell me about 3 more constellations and give me a little bit of history about the constellation."
        >>> url = "https://huggingface.co/datasets/hf-internal-testing/transformers-synthetic-assets/resolve/main/images/big_dipper.jpg"
        >>> with httpx.stream("GET", url) as response:
        ...     image1 = Image.open(BytesIO(response.read()))

        >>> url = "https://huggingface.co/datasets/hf-internal-testing/transformers-synthetic-assets/resolve/main/images/orion.jpg"
        >>> with httpx.stream("GET", url) as response:
        ...     image2 = Image.open(BytesIO(response.read()))

        >>> inputs = processor(images=[image1, image2], text=prompt, return_tensors="pt").to(model.device, torch.bfloat16)

        >>> generated_ids = model.generate(**inputs, max_new_tokens=100, do_sample=False)
        >>> processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        ```"""

        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            mm_encoder_outputs=mm_encoder_outputs,
            # additional params for the shortcut model
            use_shortcut=self.use_shortcut,
            output_vqembeds=output_vqembeds,
            **kwargs,
        )

        vq_embeds = None
        if isinstance(outputs, tuple):
            vq_embeds = outputs[1]
            shortcut_embeds = outputs[2]
            outputs = outputs[0]

        hidden_states = outputs[0]
        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        # Disallow image tokens which does not include special begin-image and end-image tokens
        image_tokens = self.model.vocabulary_mapping.image_tokens
        logits[:, :, image_tokens] = torch.finfo(logits.dtype).min

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        if self.use_shortcut and output_vqembeds:
            return (
                CausalLMOutputWithPast(
                    loss=loss,
                    logits=logits,
                    past_key_values=outputs.past_key_values,
                    hidden_states=outputs.hidden_states,
                    attentions=outputs.attentions,
                ),
                vq_embeds,
                shortcut_embeds,
            )
        
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    @torch.no_grad()
    def generate_with_shortcut(
            self,
            shortcut_type: str = "mlp",
            input_ids: torch.LongTensor | None = None,
            pixel_values: torch.FloatTensor | None = None,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.LongTensor | None = None,
            **gen_kwargs,
        ):

        embeds, mm_encoder_output_image = self.get_image_features(pixel_values=pixel_values)
        inputs_embeds = self.model.embed_tokens(input_ids)

        image_features = mm_encoder_output_image.pooler_output
        special_image_mask = self.model.get_placeholder_mask(
            input_ids, inputs_embeds=inputs_embeds, image_features=image_features
        )
        inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features)
        
        if shortcut_type == "mlp":
            shortcut_embedding = self.model.shortcut_model(embeds)
        elif shortcut_type == "one_hot":
            shortcut_vocab = self.model.shortcut_model(embeds)
            # shortcut_vocab = self.softmax(shortcut_vocab)
            shortcut_embedding = shortcut_vocab.to(self.model.embed_tokens.weight.device) @ self.model.embed_tokens.weight
        else:
            raise ValueError(f"Unsupported shortcut type: {shortcut_type}")
        
        start_idx = torch.argmax(special_image_mask.int(), dim=1).item()
        inputs_embeds[:, start_idx : start_idx + shortcut_embedding.size(1), :] = shortcut_embedding.to(inputs_embeds.device)
    
        out = self.generate(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            **gen_kwargs
        )
        return out 
