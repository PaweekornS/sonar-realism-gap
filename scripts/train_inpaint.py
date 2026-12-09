"""LoRA fine-tuning of a diffusion inpainting model (box-conditioned): SD 1.5 (default), SDXL or FLUX.1 Fill
(--base). By default one model for all
domains (--domain all), trained on every domain's full train split and conditioned on (domain, class)
through the prompt (user decision 2026-11-26: one generator per type).

Each object in the subset gives one example: its context window, a mask over the box plus its far-range
shadow side, and a class prompt. The model learns to redraw a masked object consistent with the
surrounding seabed. Only objects from that seed's subset are used (no val/test leakage).

Output: /scratch/.../inpaint_lora/<domain>_s{seed}_p{pct}/ (diffusers LoRA weights + meta.json)

Example: python scripts/train_inpaint.py --domain aquascan --seed 0 --real 0.25
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from synth import inpaint as ip  # noqa: E402
from synth.bank import read_boxes  # noqa: E402
from synth.geometry import analyze  # noqa: E402
from synth.paths import ARTIFACTS  # noqa: E402

SCRATCH = Path("/scratch/lt200304-dipmt/paweekorn")
DATA = SCRATCH / "data"
os.environ.setdefault("HF_HOME", str(SCRATCH / "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
# Diffusion inpainting bases. res: window resolution; accum: gradient accumulation (memory); FLUX is
# guidance-distilled, so its guidance value is fixed and used in both training and generation.
BASES = {
    "sd15": {"id": "stable-diffusion-v1-5/stable-diffusion-inpainting", "res": 512, "accum": 1,
             "steps": 20, "guidance": 4.0},
    "sdxl": {"id": "diffusers/stable-diffusion-xl-1.0-inpainting-0.1", "res": 1024, "accum": 2,
             "steps": 20, "guidance": 4.0},
    "flux": {"id": "black-forest-labs/FLUX.1-Fill-dev", "res": 512, "accum": 4,
             "steps": 28, "guidance": 30.0, "max_seq": 128},
}
NAMES = {"cylinder2": ["cylinder", "manta"], "mine": ["MILCO", "NOMBO"], "aquascan": ["human"]}
# Global class index over all domains: the conditioning of the pooled generators.
CLASSES = [(d, n) for d in NAMES for n in NAMES[d]]


def base_path(key):
    """Local snapshot folder of a base model. Loading by repo id offline fails when the snapshot lacks files
    diffusers never reads (FLUX's single-file checkpoints are not downloaded), so load from the folder."""
    repo = BASES[key]["id"]
    hub = Path(os.environ["HF_HOME"]) / "hub" / ("models--" + repo.replace("/", "--"))
    ref = hub / "refs" / "main"
    return str(hub / "snapshots" / ref.read_text().strip()) if ref.exists() else repo


def global_class(domain, c):
    return CLASSES.index((domain, NAMES[domain][c]))


def ui_mask(domain, image):
    if domain != "aquascan":
        return None
    m = cv2.imread(str(DATA / domain / "uimask" / image.name), cv2.IMREAD_GRAYSCALE)
    return None if m is None else m > 0


def build_examples(domain, files):
    """(image path, box, global class, starboard) for every labelled object in the subset."""
    out = []
    for f in files:
        img = DATA / domain / "images" / f
        gray = cv2.imread(str(img), cv2.IMREAD_GRAYSCALE)
        h, w = gray.shape
        swath = analyze(gray, ui_mask(domain, img))
        for c, x0, y0, x1, y1 in read_boxes(DATA / domain / "labels" / f"{img.stem}.txt", w, h):
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
            if x1 - x0 >= 3 and y1 - y0 >= 3:
                out.append((img, (x0, y0, x1, y1), global_class(domain, c), swath.side((x0 + x1) / 2) > 0))
    return out


def sample(ex, rng, res=ip.RES):
    """One augmented (image, mask) pair in [-1, 1] / {0, 1}, canonical orientation."""
    img, box, c, starboard = ex
    gray = cv2.imread(str(img), cv2.IMREAD_GRAYSCALE)
    h, w = gray.shape
    wx, wy, side = ip.window(box, w, h)
    jitter = int(0.15 * side)  # shift the object inside the window so position is not fixed
    wx = int(np.clip(wx + rng.randint(-jitter, jitter), 0, w - side))
    wy = int(np.clip(wy + rng.randint(-jitter, jitter), 0, h - side))
    win = (wx, wy, side)
    im = ip.crop(gray, win, starboard, res).astype(np.float32) / 127.5 - 1
    m = ip.mask_in_window(box, win, starboard, res)
    if rng.random() < 0.5:  # along-track flip keeps the physics (shadow still points right)
        im, m = im[::-1].copy(), m[::-1].copy()
    return im, m, c


def batches(examples, args, rng, res):
    """Micro-batches of (image (B,3,res,res), mask (B,1,res,res), global class (B,)), on the GPU."""
    micro = args.batch // args.accum
    for _ in range(args.accum):
        b = [sample(examples[rng.randrange(len(examples))], rng, res) for _ in range(micro)]
        im = torch.tensor(np.stack([x[0] for x in b]))[:, None].repeat(1, 3, 1, 1).cuda()
        m = torch.tensor(np.stack([x[1] for x in b]))[:, None].cuda()
        yield im, m, [x[2] for x in b]


def add_lora(model, rank):
    from peft import LoraConfig
    model.requires_grad_(False)
    model.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian",
                                 target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:  # LoRA weights train in fp32 even when the frozen model is bf16
        p.data = p.data.float()
    return params


def train_sd15(args, examples, rng, out):
    """SD 1.5 inpainting (the phase-1/2 generator; unchanged)."""
    from diffusers import DDPMScheduler, StableDiffusionInpaintPipeline
    from peft.utils import get_peft_model_state_dict
    dev = "cuda"
    pipe = StableDiffusionInpaintPipeline.from_pretrained(base_path("sd15"), variant="fp16",
                                                          torch_dtype=torch.float16, safety_checker=None)
    vae, text_encoder, tokenizer = pipe.vae.to(dev), pipe.text_encoder.to(dev), pipe.tokenizer
    unet = pipe.unet.to(dev, dtype=torch.float32)
    params = add_lora(unet, args.rank)
    opt = torch.optim.AdamW(params, lr=args.lr)
    sched = DDPMScheduler.from_config(pipe.scheduler.config)

    with torch.no_grad():
        texts = [ip.prompt(d, n) for d, n in CLASSES] + [""]
        tok = tokenizer(texts, padding="max_length", max_length=tokenizer.model_max_length, return_tensors="pt")
        emb = text_encoder(tok.input_ids.to(dev))[0].float()  # rows: classes..., then empty (CFG dropout)

    def save(path):
        StableDiffusionInpaintPipeline.save_lora_weights(path, unet_lora_layers=get_peft_model_state_dict(unet))

    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        for im, m, c in batches(examples, args, rng, BASES["sd15"]["res"]):
            cls = torch.tensor([x if rng.random() > 0.1 else len(CLASSES) for x in c], device=dev)
            with torch.no_grad():
                lat = vae.encode(im.half()).latent_dist.sample().float() * vae.config.scaling_factor
                masked = vae.encode((im * (1 - m)).half()).latent_dist.sample().float() * vae.config.scaling_factor
            m64 = F.interpolate(m, size=lat.shape[-2:], mode="nearest")
            noise = torch.randn_like(lat)
            t = torch.randint(0, sched.config.num_train_timesteps, (lat.shape[0],), device=dev)
            noisy = sched.add_noise(lat, noise, t)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = unet(torch.cat([noisy, m64, masked], 1), t, encoder_hidden_states=emb[cls]).sample
            # weight the masked region more: that is where the object must be drawn
            loss = ((1.0 + 4.0 * m64) * (pred.float() - noise) ** 2).mean() / args.accum
            loss.backward()
        opt.step()
        log(step, loss * args.accum, args, out, save)
    save(out)


def train_sdxl(args, examples, rng, out):
    """SDXL inpainting: same objective as SD 1.5 (9-channel UNet, epsilon prediction), plus SDXL's two
    text encoders, pooled text embedding and size conditioning. The fp16 SDXL VAE overflows, so it runs
    in fp32."""
    from diffusers import DDPMScheduler, StableDiffusionXLInpaintPipeline
    from peft.utils import get_peft_model_state_dict
    dev, res = "cuda", BASES["sdxl"]["res"]
    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(base_path("sdxl"), variant="fp16",
                                                            torch_dtype=torch.float16).to(dev)
    with torch.no_grad():
        texts = [ip.prompt(d, n) for d, n in CLASSES] + [""]
        emb, _, pooled, _ = pipe.encode_prompt(texts, device=dev, do_classifier_free_guidance=False)
        emb, pooled = emb.float(), pooled.float()
        emb[-1], pooled[-1] = 0, 0  # force_zeros_for_empty_prompt, as the pipeline does at inference
    pipe.text_encoder, pipe.text_encoder_2 = None, None
    torch.cuda.empty_cache()
    vae = pipe.vae.to(dtype=torch.float32)
    unet = pipe.unet.to(dtype=torch.bfloat16)
    unet.enable_gradient_checkpointing()
    params = add_lora(unet, args.rank)
    opt = torch.optim.AdamW(params, lr=args.lr)
    sched = DDPMScheduler.from_config(pipe.scheduler.config)
    time_ids = torch.tensor([[res, res, 0, 0, res, res]], dtype=torch.float32, device=dev)

    def save(path):
        StableDiffusionXLInpaintPipeline.save_lora_weights(path, unet_lora_layers=get_peft_model_state_dict(unet))

    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        for im, m, c in batches(examples, args, rng, res):
            cls = torch.tensor([x if rng.random() > 0.1 else len(CLASSES) for x in c], device=dev)
            with torch.no_grad():
                lat = vae.encode(im).latent_dist.sample() * vae.config.scaling_factor
                masked = vae.encode(im * (1 - m)).latent_dist.sample() * vae.config.scaling_factor
            m_lat = F.interpolate(m, size=lat.shape[-2:], mode="nearest")
            noise = torch.randn_like(lat)
            t = torch.randint(0, sched.config.num_train_timesteps, (lat.shape[0],), device=dev)
            noisy = sched.add_noise(lat, noise, t)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = unet(torch.cat([noisy, m_lat, masked], 1), t, encoder_hidden_states=emb[cls],
                            added_cond_kwargs={"text_embeds": pooled[cls],
                                               "time_ids": time_ids.repeat(len(c), 1)}).sample
            loss = ((1.0 + 4.0 * m_lat) * (pred.float() - noise) ** 2).mean() / args.accum
            loss.backward()
        opt.step()
        log(step, loss * args.accum, args, out, save)
    save(out)


def train_flux(args, examples, rng, out):
    """FLUX.1 Fill [dev]: rectified flow. The transformer sees the packed noisy latents concatenated with
    the packed masked-image latents and the packed mask, as in FluxFillPipeline, and predicts
    (noise - clean latents). Guidance-distilled: the guidance value is an input, fixed to the one used at
    generation. Text embeddings are computed once, then the text encoders are freed."""
    from diffusers import FluxFillPipeline
    from peft.utils import get_peft_model_state_dict
    dev, res, cfg = "cuda", BASES["flux"]["res"], BASES["flux"]
    pipe = FluxFillPipeline.from_pretrained(base_path("flux"), torch_dtype=torch.bfloat16)
    pipe.text_encoder.to(dev), pipe.text_encoder_2.to(dev)
    with torch.no_grad():
        emb, pooled, text_ids = pipe.encode_prompt([ip.prompt(d, n) for d, n in CLASSES], device=dev,
                                                   max_sequence_length=cfg["max_seq"])
    pipe.text_encoder, pipe.text_encoder_2 = None, None
    torch.cuda.empty_cache()
    vae, tr = pipe.vae.to(dev), pipe.transformer.to(dev)
    tr.enable_gradient_checkpointing()
    params = add_lora(tr, args.rank)
    opt = torch.optim.AdamW(params, lr=args.lr)
    ch = vae.config.latent_channels

    def save(path):
        FluxFillPipeline.save_lora_weights(path, transformer_lora_layers=get_peft_model_state_dict(tr))

    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        for im, m, c in batches(examples, args, rng, res):
            b = len(c)
            cls = torch.tensor(c, device=dev)
            with torch.no_grad():
                lat = (vae.encode(im.to(torch.bfloat16)).latent_dist.sample() - vae.config.shift_factor) \
                    * vae.config.scaling_factor
                h, w = lat.shape[-2:]
                x0 = pipe._pack_latents(lat, b, ch, h, w)
                mask_p, masked_p = pipe.prepare_mask_latents(m.to(torch.bfloat16), (im * (1 - m)).to(torch.bfloat16),
                                                             b, ch, 1, res, res, torch.bfloat16, dev, None)
                cond = torch.cat([masked_p, mask_p], -1)
                img_ids = pipe._prepare_latent_image_ids(b, h // 2, w // 2, dev, torch.bfloat16)
                m_tok = pipe._pack_latents(F.interpolate(m, size=(h, w), mode="nearest"), b, 1, h, w).mean(-1)
            # logit-normal timesteps (SD3 / FLUX training practice)
            sigma = torch.sigmoid(torch.randn(b, device=dev))[:, None, None]
            noise = torch.randn_like(x0)
            xt = ((1 - sigma) * x0.float() + sigma * noise.float()).to(torch.bfloat16)
            pred = tr(hidden_states=torch.cat([xt, cond], 2), timestep=sigma.flatten().to(torch.bfloat16),
                      guidance=torch.full((b,), cfg["guidance"], device=dev, dtype=torch.bfloat16),
                      pooled_projections=pooled[cls], encoder_hidden_states=emb[cls], txt_ids=text_ids,
                      img_ids=img_ids, return_dict=False)[0]
            target = noise.float() - x0.float()
            loss = ((1.0 + 4.0 * m_tok[..., None]) * (pred.float() - target) ** 2).mean() / args.accum
            loss.backward()
        opt.step()
        log(step, loss * args.accum, args, out, save)
    save(out)


def log(step, loss, args, out, save):
    if step == 1:
        log.t0 = time.time()
    if step % 250 == 0 or step in (1, 10) or step == args.steps:
        rate = (time.time() - log.t0) / max(1, step - 1)
        print(f"step {step} loss {loss.item():.4f} ({rate:.2f} s/step, peak GPU "
              f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB)", flush=True)
    if args.save_every and step % args.save_every == 0 and step < args.steps:
        save(out / f"step{step}")


TRAIN = {"sd15": train_sd15, "sdxl": train_sdxl, "flux": train_flux}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="sd15", choices=list(BASES))
    ap.add_argument("--domain", default="all", choices=["all", *NAMES])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--real", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=0, help="gradient accumulation (default: per base)")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--name", default="", help="suffix of the output folder, for variants (e.g. r32)")
    ap.add_argument("--save-every", type=int, default=0, help="also save LoRA checkpoints every N steps")
    ap.add_argument("--workers", type=int, default=0, help="accepted for scripts/slurm/array.sh; unused")
    args = ap.parse_args()
    args.accum = args.accum or BASES[args.base]["accum"]
    assert args.batch % args.accum == 0

    pct = round(args.real * 100)
    examples = []
    for d in (NAMES if args.domain == "all" else [args.domain]):
        split = REPO / "data" / "splits" / d / ("train.txt" if pct == 100 else f"train_s{args.seed}_p{pct}.txt")
        examples += build_examples(d, split.read_text().split())
    out = ARTIFACTS / "inpaint_lora" / (f"{args.domain}_s{args.seed}_p{pct}" + (f"_{args.name}" if args.name else ""))
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(examples)} objects -> {out}  (base {args.base})", flush=True)
    torch.manual_seed(args.seed)
    TRAIN[args.base](args, examples, random.Random(args.seed), out)
    (out / "meta.json").write_text(json.dumps({**vars(args), "n_objects": len(examples),
                                               "base": BASES[args.base]["id"], "base_key": args.base}, indent=2))


if __name__ == "__main__":
    main()
