"""Upstream Llama with MiniGPT's per-example loss reduction.

Keep generation, cache objects and attention implementations in Transformers,
rather than copying its version-specific decoder forward method.
"""

import torch
import torch.nn.functional as F
from transformers import LlamaForCausalLM as TransformersLlamaForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast


class LlamaForCausalLM(TransformersLlamaForCausalLM):
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        reduction="mean",
        **kwargs,
    ):
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError(f"Unsupported loss reduction: {reduction}")
        return_dict = self.config.use_return_dict if return_dict is None else return_dict
        if labels is not None:
            # Generation may request only the last logits; training needs all of them.
            kwargs.pop("logits_to_keep", None)
            kwargs.pop("num_logits_to_keep", None)
        outputs = super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=None,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            **kwargs,
        )
        # Preserve MiniGPT's fp32 logits for downstream image-gradient losses.
        outputs.logits = outputs.logits.float()
        if labels is not None:
            logits = outputs.logits.float()
            shifted_logits = logits[..., :-1, :].contiguous()
            shifted_labels = labels[..., 1:].to(logits.device).contiguous()
            loss = F.cross_entropy(
                shifted_logits.view(-1, logits.shape[-1]),
                shifted_labels.view(-1),
                reduction=reduction,
            )
            if reduction == "none":
                # Preserve the original normalization, including ignored positions.
                loss = loss.view(logits.shape[0], -1).mean(dim=1)
            outputs = CausalLMOutputWithPast(
                loss=loss, logits=logits, past_key_values=outputs.past_key_values,
                hidden_states=outputs.hidden_states, attentions=outputs.attentions,
            )
        return outputs if return_dict else outputs.to_tuple()
