"""Offline small-model checks; MINIGPT_TEST_DEVICE selects cpu or a CUDA device."""
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault('HF_HUB_OFFLINE', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'external'))

import torch
import torch.nn.functional as F
from transformers import LlamaConfig
from minigpt4.models.modeling_llama import LlamaForCausalLM
from minigpt4.models.Qformer import BertConfig, BertLMHeadModel
from minigpt4.conversation.conversation import StoppingCriteriaSub

DEVICE = os.environ.get('MINIGPT_TEST_DEVICE', 'cpu')


class CompatibilityTests(unittest.TestCase):
    def test_llama_loss_gradients_and_generation(self):
        model = LlamaForCausalLM(LlamaConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
            bos_token_id=1, eos_token_id=2, pad_token_id=0,
        )).to(DEVICE).eval().requires_grad_(False)
        ids = torch.tensor([[1, 4, 5, 6], [1, 7, 8, 9]], device=DEVICE)
        embeds = model.get_input_embeddings()(ids).detach().requires_grad_()
        labels = ids.clone()
        labels[:, 1] = -100
        output = model(inputs_embeds=embeds, labels=labels, reduction='none', use_cache=False)
        expected = F.cross_entropy(
            output.logits[:, :-1].reshape(-1, 32), labels[:, 1:].reshape(-1),
            reduction='none',
        ).view(2, -1).mean(1)
        torch.testing.assert_close(output.loss, expected)
        output.loss.sum().backward()
        self.assertTrue(torch.isfinite(embeds.grad).all())
        self.assertGreater(embeds.grad.abs().sum().item(), 0)
        result = model(input_ids=ids, labels=labels, return_dict=False, use_cache=False)
        self.assertEqual(result[0].ndim, 0)
        generated = model.generate(inputs_embeds=embeds.detach(), max_new_tokens=2, do_sample=False)
        self.assertEqual(generated.shape[0], 2)
        self.assertGreater(generated.shape[1], 0)

    def test_qformer_query_gradients(self):
        config = BertConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2,
        )
        config.encoder_width = 12
        config.add_cross_attention = True
        config.cross_attention_freq = 1
        config.query_length = 2
        model = BertLMHeadModel(config).to(DEVICE).eval().requires_grad_(False)
        image = torch.randn(1, 3, 12, device=DEVICE, requires_grad=True)
        output = model.bert(
            query_embeds=torch.randn(1, 2, 16, device=DEVICE), encoder_hidden_states=image,
            encoder_attention_mask=torch.tensor([[1, 1, 0]], device=DEVICE), return_dict=True,
        )
        self.assertEqual(output.last_hidden_state.shape, (1, 2, 16))
        output.last_hidden_state[..., 0].sum().backward()
        self.assertTrue(torch.isfinite(image.grad).all())
        self.assertGreater(image.grad[:, :2].abs().sum().item(), 0)
        torch.testing.assert_close(image.grad[:, 2], torch.zeros_like(image.grad[:, 2]))

    def test_stop_sequences_are_per_example(self):
        stop = StoppingCriteriaSub(stops=[torch.tensor([4, 5], device=DEVICE)])
        self.assertEqual(stop(torch.tensor([[1], [4]], device=DEVICE), None).tolist(), [False, False])
        self.assertEqual(stop(torch.tensor([[4, 5], [1, 6]], device=DEVICE), None).tolist(), [True, False])
