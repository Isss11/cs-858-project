# External code

`minigpt4/` is vendored from
[`abc03570128/Jailbreaking-Attack-against-Multimodal-Large-Language-Model`](https://github.com/abc03570128/Jailbreaking-Attack-against-Multimodal-Large-Language-Model),
which is based on MiniGPT-4.

Local compatibility changes:

- load `bert-base-uncased` from Hugging Face instead of an author-local path;
- use the public BLIP-2 Q-Former checkpoint URL;
- allow the Vicuna path to be overridden by the experiment model loader.
