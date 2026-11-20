"""Run the unsupervised embedding-distortion attack (Eq. 1) on UniTok and visualize reconstructions (cf. Fig. 2).

Example:
    python attack_demo.py --img robin_fraser.jpg --eps 4 8 --n_iter 100 --out_dir attack_out
"""
import argparse
import os

import torch
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image

from attacks.tokenizer_attack import embedding_distortion_attack, token_change_stats, tokenize
from models.unitok import UniTok
from utils.config import Args


def load_unitok(ckpt_path: str, device: str):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = Args()
    cfg.load_state_dict(ckpt["args"])
    model = UniTok(cfg)
    model.load_state_dict(ckpt["trainer"]["unitok"])
    model.eval().requires_grad_(False)  # gradients only w.r.t. the input
    # the checkpoint's training config enables (reentrant) gradient checkpointing, which breaks
    # autograd.grad w.r.t. the input image; it only saves memory during training, so turn it off
    for m in model.modules():
        if hasattr(m, "grad_checkpointing"):
            m.grad_checkpointing = False
    # only the image tokenizer path is needed; keep the CLIP text tower on CPU
    for name in ("encoder", "quant_proj", "quantizer", "post_quant_proj", "decoder"):
        getattr(model, name).to(device)
    return model, cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--img", default="robin_fraser.jpg")
    p.add_argument("--ckpt", default="unitok_tokenizer.pth")
    p.add_argument("--eps", type=float, nargs="+", default=[4, 8], help="l_inf radii in units of 1/255")
    p.add_argument("--n_iter", type=int, default=100)
    p.add_argument("--out_dir", default="attack_out")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    unitok, cfg = load_unitok(args.ckpt, device)
    os.makedirs(args.out_dir, exist_ok=True)

    preprocess = transforms.Compose([
        transforms.Resize(int(cfg.img_size * cfg.resize_ratio)),
        transforms.CenterCrop(cfg.img_size),
        transforms.ToTensor(),  # [0, 1]
    ])
    x = preprocess(Image.open(args.img).convert("RGB")).unsqueeze(0).to(device)
    stem = os.path.splitext(os.path.basename(args.img))[0]

    def reconstruct(z):
        with torch.no_grad():
            return unitok.idx_to_img(tokenize(unitok, z)).add(1).div(2).clamp(0, 1)

    inputs, recs = [x], [reconstruct(x)]
    for eps in args.eps:
        x_adv, loss = embedding_distortion_attack(unitok, x, eps=eps / 255, n_iter=args.n_iter, verbose=True)
        x_adv_8bit = x_adv.mul(255).round().div(255)  # what survives saving as PNG
        s, s8 = token_change_stats(unitok, x, x_adv), token_change_stats(unitok, x, x_adv_8bit)
        print(f"eps={eps:g}/255  loss={loss.item():.2f}  linf={s['linf_255']:.2f}/255  "
              f"codes changed={s['codes_changed_frac']:.1%}  positions changed={s['positions_changed_frac']:.1%}  "
              f"(after 8-bit rounding: {s8['codes_changed_frac']:.1%} / {s8['positions_changed_frac']:.1%})")
        save_image(x_adv_8bit, f"{args.out_dir}/{stem}_adv_eps{eps:g}.png")
        torch.save(x_adv.cpu(), f"{args.out_dir}/{stem}_adv_eps{eps:g}.pt")
        inputs.append(x_adv)
        recs.append(reconstruct(x_adv))

    # top row: clean + adversarial inputs; bottom row: their UniTok reconstructions
    save_image(torch.cat(inputs + recs), f"{args.out_dir}/{stem}_grid.png", nrow=len(inputs), padding=4, pad_value=1)
    print(f"saved {args.out_dir}/{stem}_grid.png  (columns: clean, " + ", ".join(f"eps={e:g}/255" for e in args.eps) + ")")


if __name__ == "__main__":
    main()
