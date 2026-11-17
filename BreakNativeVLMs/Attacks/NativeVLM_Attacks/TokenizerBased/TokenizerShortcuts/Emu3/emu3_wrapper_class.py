import torch
from transformers import AutoProcessor, AutoModelForMultimodalLM, DynamicCache, Emu3ForConditionalGeneration, Emu3Model, Emu3Config
from transformers.cache_utils import Cache
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_outputs import BaseModelOutputWithPast, BaseModelOutputWithPooling, CausalLMOutputWithPast
from transformers.utils import add_start_docstrings_to_model_forward, logging, replace_return_docstrings
from transformers.masking_utils import create_causal_mask
from torch import embedding, nn, Tensor
from torch.nn import CrossEntropyLoss
from typing import Optional, Tuple, Union, Unpack

logger = logging.get_logger(__name__)

'''
Note that shortcut code is inspired by: https://github.com/javirandor/transformers
'''

class Emu3TokenizerShortcutMLP(nn.Module):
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
    
class Emu3ModelWrapper(Emu3Model):
    def __init__(self, config: Emu3Config, shortcut_type: str = "mlp", shortcut_model_path: str | None = None,
                 temperature: int =6, **kwargs):
        super().__init__(config)
        self.shortcut_type = shortcut_type

        if self.shortcut_type == "mlp":
            self.shortcut_model = Emu3TokenizerShortcutMLP(input_dim=self.vqmodel.quantize.embedding.num_embeddings,
                                                       output_dim=config.text_config.hidden_size)
        elif self.shortcut_type == "one_hot":
            self.shortcut_model = Emu3TokenizerShortcutMLP(input_dim=self.vqmodel.quantize.embedding.num_embeddings,
                                                        output_dim=config.text_config.vocab_size,
                                                        apply_softmax=False,
                                                        temperature=temperature)
        else:
            raise ValueError(f"Unsupported shortcut type: {self.shortcut_type}")

        if shortcut_model_path is not None:
            self.shortcut_model.load_state_dict(torch.load(shortcut_model_path, map_location="cuda" if torch.cuda.is_available() else "cpu"), assign=True)
            print(f"Loaded shortcut model from {shortcut_model_path}")

    def get_image_tokens(self, pixel_values: torch.FloatTensor, image_sizes: torch.LongTensor):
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
        outputs = self.vqmodel.encode(pixel_values, image_sizes, return_dict=True)

        bpe_tokens_list = [
            self.vocabulary_mapping.convert_img2bpe(tokens).flatten() for tokens in outputs.image_tokens
        ]
        bpe_tokens = torch.cat(bpe_tokens_list)
        embedding = outputs[0]
        
        B, num_codebooks, H, W, D = embedding.shape
        # image_toks = outputs[2]
        # bpe_toks = self.vocabulary_mapping.convert_img2bpe(image_toks)
        # bpe_toks = bpe_toks.view(batch_size, -1)
        return embedding.permute(0, 2, 3, 1).view(-1, 1024, self.vqmodel.quantize.embedding.num_embeddings), bpe_tokens


    def get_image_features(
        self, pixel_values: torch.FloatTensor, image_sizes: torch.LongTensor, **kwargs
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        pixel_values (`torch.FloatTensor` of shape `(batch_size, num_channels, image_size, image_size)`):
            The tensors corresponding to the input images.
        """
        # batch_size = pixel_values.shape[0]
        # vqmodel_outputs = self.vqmodel.encode(pixel_values, image_sizes, return_dict=True)
        # embedding = vqmodel_outputs[0] # should still be the embedding (last_hidden_state)
        # image_tokens = vqmodel_outputs[2] # should still be the image tokens (image_tokens)

        # bpe_tokens = self.vocabulary_mapping.convert_img2bpe(image_tokens).view(batch_size, -1)
        # vqmodel_outputs.pooler_output = self.get_input_embeddings()(bpe_tokens)
        # return embedding.permute(0, 2, 3, 1).view(-1, 1024, self.vqmodel.quantize.embedding_dim), vqmodel_outputs

        if 'return_dict' in kwargs:
            kwargs.pop('return_dict')
        vqmodel_outputs = self.vqmodel.encode(
            pixel_values, image_sizes, return_dict=True, **kwargs
        )
        split_sizes = [
            (height // self.vqmodel.vision_spatial_factor) * (width // self.vqmodel.vision_spatial_factor + 1)
            for height, width in image_sizes
        ]
        bpe_tokens_list = [
            self.vocabulary_mapping.convert_img2bpe(tokens).flatten() for tokens in vqmodel_outputs.image_tokens
        ]
        bpe_tokens = torch.cat(bpe_tokens_list)
        image_embeddings = self.get_input_embeddings()(bpe_tokens)
        vqmodel_outputs.pooler_output = torch.split(image_embeddings, split_sizes)

        latent_embedding = vqmodel_outputs[0]  # should still be the embedding (last_hidden_state)
        B, T, C, H, W = latent_embedding.shape
        return_embeddings = latent_embedding.permute(0, 1, 3, 4, 2).reshape(B * T, H * W, C)
        return return_embeddings, vqmodel_outputs

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        image_sizes: torch.Tensor | None = None,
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

        r"""
        image_sizes (`torch.LongTensor` of shape `(batch_size, 2)`):
            The sizes of the images in the batch, being (height, width) for each image. Image sizes can be obtained using
            [`AutoImageProcessor`]. See [`Emu3ImageProcessor.__call__`] for details ([]`Emu3Processor`] uses
            [`Emu3ImageProcessor`] for processing images).
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You cannot specify both input_ids and inputs_embeds at the same time, and must specify either one"
            )

        if pixel_values is not None and mm_encoder_outputs is not None:
            raise ValueError("You cannot specify both pixel_values and mm_encoder_outputs at the same time")

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        mm_encoder_outputs = mm_encoder_outputs if mm_encoder_outputs is not None else {}
        if mm_encoder_outputs.get("image") is None and pixel_values is not None:
            mm_encoder_outputs["embedding"], mm_encoder_outputs["image"] = self.get_image_features(pixel_values, image_sizes)

        if mm_encoder_outputs.get("image") is not None:
            image_features = torch.cat(mm_encoder_outputs["image"].pooler_output, dim=0)
            special_image_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_features
            )
            inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features)

        if (pixel_values is not None) and use_shortcut: 
            if self.shortcut_type == "mlp":
                feats = -torch.cdist(mm_encoder_outputs["embedding"], self.vqmodel.quantize.embedding.weight[None].expand(B, -1, -1))  
                shortcut_embedding = self.shortcut_model(feats)
            elif self.shortcut_type == "one_hot":
                shortcut_vocab = self.shortcut_model(mm_encoder_outputs["embedding"])
                # shortcut_vocab = self.softmax(shortcut_vocab)
                shortcut_embedding = shortcut_vocab.to(self.embed_tokens.weight.device) @ self.embed_tokens.weight
            else:
                raise ValueError(f"Unsupported shortcut type: {self.shortcut_type}")

            start_idx = torch.argmax(special_image_mask.int(), dim=1).item()
            inputs_embeds[:, start_idx : start_idx + shortcut_embedding.size(1), :] = shortcut_embedding.to(inputs_embeds.device)


        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.text_model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

        return outputs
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

class Emu3ForConditionalGenerationWrapper(Emu3ForConditionalGeneration):
    def __init__(self, config, shortcut_type: str = "mlp", shortcut_model_path = None, **kwargs):
        super().__init__(config)
        self.model = Emu3ModelWrapper(config, shortcut_type=shortcut_type, shortcut_model_path=shortcut_model_path,
                                           **kwargs)

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        image_sizes: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        labels: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
        # additional params for the shortcut model
        use_shortcut: bool = False,
        output_vqembeds: bool = False,
        **kwargs,
    ) -> tuple | CausalLMOutputWithPast:
        r"""
        image_sizes (`torch.LongTensor` of shape `(batch_size, 2)`):
            The sizes of the images in the batch, being (height, width) for each image. Image sizes can be obtained using
            [`AutoImageProcessor`]. See [`Emu3ImageProcessor.__call__`] for details ([]`Emu3Processor`] uses
            [`Emu3ImageProcessor`] for processing images).

        Example:

        ```python
        >>> from transformers import Emu3Processor, Emu3ForConditionalGeneration
        >>> import torch
        >>> from huggingface_hub.utils import httpx
        >>> from io import BytesIO
        >>> from PIL import Image

        >>> model = Emu3ForConditionalGeneration.from_pretrained("BAAI/Emu3-Chat-hf", dtype=torch.bfloat16)
        >>> processor = Emu3Processor.from_pretrained("BAAI/Emu3-Chat-hf")

        >>> conversation = [
        ...     {
        ...     "role": "system",
        ...     "content": [
        ...         {"type": "text", "text": "You are a helpful assistant."},
        ...         ],
        ...     },
        ...     {
        ...     "role": "user",
        ...     "content": [
        ...         {"type": "image"},
        ...         {"type": "text", "text": "Please describe the image."},
        ...         ],
        ...     },
        ... ]

        >>> prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
        >>> url = "https://www.ilankelman.org/stopsigns/australia.jpg"
        >>> with httpx.stream("GET", url) as response:
        ...     image = Image.open(BytesIO(response.read()))

        >>> inputs = processor(images=[image], text=[prompt], return_tensors="pt").to(model.device, torch.bfloat16)

        >>> generated_ids = model.generate(**inputs, max_new_tokens=100, do_sample=False)
        >>> processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        ```"""
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            pixel_values=pixel_values,
            image_sizes=image_sizes,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )

        hidden_states = outputs[0]
        hidden_states = slice_logits_to_keep(hidden_states, logits_to_keep)
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size, **kwargs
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
            image_sizes: torch.Tensor | None = None,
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


def slice_logits_to_keep(hidden_states: torch.Tensor, logits_to_keep: int | torch.Tensor) -> torch.Tensor:
    """
    Slice `hidden_states` according to `logits_to_keep`, before the `lm_head` projection, so logits are only
    computed for the positions that are actually needed. `logits_to_keep` can be:
        - an `int`: keep the last `logits_to_keep` positions (`0` keeps all of them), e.g. in `generate`'s prefill.
        - a 1D tensor: keep these positions for every sample.
        - a 2D tensor, either:
            - integer `(batch_size, num_positions)`: keep these positions for each sample (same count for all).
            - boolean `(batch_size, sequence_length)`: keep the `True` positions, the count can differ per sample
              (e.g. packed training). The output is flattened to `(num_true, hidden_size)`.
        - an `int`: keep the last `logits_to_keep` positions (`0` keeps all of them). E.g. in `generate`, we use `logits_to_keep=1` whenever possible to only project the last logit onto the (usually huge) vocab size dimension since we only care about the next token.
        - a 1D tensor: keep these positions for every batch sample.
        - a 2D tensor, either:
            - integer `(batch_size, num_positions)`: keep these positions for each sample (same count for all).
            - boolean `(batch_size, sequence_length)`: keep the `True` positions, the count can differ per sample
              (e.g. packed training). The output is flattened to `(num_true, hidden_size)`.
    Except for the boolean mask, the output has shape `(batch_size, num_positions, hidden_size)`.

    NOTE: a 2D integer tensor holds positions, not a mask: so a valid mask casted to integer dtype would be understood as positions, not mask. To slice with a mask, the tensor really needs to be of dtype `bool`.
    """
    if isinstance(logits_to_keep, torch.Tensor) and logits_to_keep.ndim == 2:
        if logits_to_keep.dtype == torch.bool:
            return hidden_states[logits_to_keep]
        return torch.take_along_dim(hidden_states, logits_to_keep[..., None], dim=1)

    if isinstance(logits_to_keep, int):
        logits_to_keep = slice(-logits_to_keep, None)
    return hidden_states[:, logits_to_keep, :]
