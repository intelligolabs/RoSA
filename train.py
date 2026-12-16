import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

import warnings
import logging
warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)

import argparse
import json
import math
import re
import time
from pathlib import Path

import lightning as L
import numpy as np
import torch
import torch.nn.functional as F
import transformers
import wandb
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from utils.func import batch_align, longclip_pos_embeddings, print_trainable_parameters

torch.autograd.set_detect_anomaly(True)
try:
    torch.set_float32_matmul_precision("medium")
except Exception:
    pass


def get_run_tag(args):
    model_name = os.path.splitext(os.path.basename(args.model))[0]
    dataset_name = os.path.splitext(os.path.basename(args.dataset))[0]
    return f"{model_name}_{dataset_name}"


def get_weight_path(args, epoch):
    return os.path.join(
        args.output_dir,
        f"Long_{get_run_tag(args)}_{epoch+1}_{args.image_size}.pth",
    )


def _extract_epoch_from_weight(path, args):
    # Expected: Long_<model>_<dataset>_<epoch>_<image_size>.pth
    run_tag = re.escape(get_run_tag(args))
    image_size = re.escape(str(args.image_size))
    pattern = rf"^Long_{run_tag}_(\d+)_{image_size}\.pth$"
    m = re.match(pattern, os.path.basename(path))
    if not m:
        return None
    return int(m.group(1))


def _adapt_state_dict_keys_for_model(state_dict, model_state_dict):
    state_has_module = all(k.startswith("module.") for k in state_dict.keys())
    model_has_module = all(k.startswith("module.") for k in model_state_dict.keys())
    if state_has_module == model_has_module:
        return state_dict
    if state_has_module and not model_has_module:
        return {k[len("module."):]: v for k, v in state_dict.items()}
    return {f"module.{k}": v for k, v in state_dict.items()}


def _load_model_state_dict(model, state_dict):
    try:
        model.load_state_dict(state_dict, strict=True)
        return
    except RuntimeError:
        adapted = _adapt_state_dict_keys_for_model(state_dict, model.state_dict())
        model.load_state_dict(adapted, strict=True)


def find_auto_resume_path(args):
    candidates = []
    for p in Path(args.output_dir).glob(f"Long_{get_run_tag(args)}_*_{args.image_size}.pth"):
        epoch_num = _extract_epoch_from_weight(str(p), args)
        if epoch_num is not None:
            candidates.append((epoch_num, str(p)))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]


class DLoader(Dataset):
    def __init__(self, data_list, processor, new_max_token, fore_type='hard'):
        self.data_list = data_list
        self.processor = processor
        self.new_max_token = new_max_token
        self.fore_type = fore_type

    def __len__(self):
        return len(self.data_list)

    def _get_first(self, item, keys):
        for k in keys:
            if k in item and item[k]:
                return item[k]
        raise KeyError(f"Missing any of keys {keys} in item")

    def _load_image(self, id: int, name_list: list):
        item = self.data_list[id]
        img_path = self._get_first(item, name_list)
        return Image.open(img_path).convert("RGB")

    def _load_target(self, id: int, name_list: list):
        item = self.data_list[id]
        return self._get_first(item, name_list)

    def extract_bg_pil(self, image_path, mask_path):
        """Return the image with the salient region (white in the mask) painted white."""
        img = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        if img.size != mask.size:
            mask = mask.resize(img.size)

        background_canvas = Image.new("RGB", img.size, (255, 255, 255))
        mask_inv = ImageOps.invert(mask)
        return Image.composite(img, background_canvas, mask_inv)

    def _extract_salient_clauses_v2(self, original_caption, t_salient_list):
        """Keep the clauses of the caption that contain every keyword of some phrase in t_salient_list."""
        clauses = [c.strip() for c in re.split(r'[;.]', original_caption) if c.strip()]
        extracted_clauses = []

        stopwords = {'a', 'an', 'the', 'with', 'and', 'of', 'in', 'on'}

        for clause in clauses:
            clause_words = set(re.findall(r'\b\w+\b', clause.lower()))

            for salient_item in t_salient_list:
                salient_words = set(re.findall(r'\b\w+\b', salient_item.lower()))
                salient_keywords = salient_words - stopwords

                if salient_keywords.issubset(clause_words):
                    extracted_clauses.append(clause)
                    break

        if not extracted_clauses:
            return original_caption

        return ", and ".join(extracted_clauses) + "."

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        image = self._load_image(idx, ["original_filename", "filename"])
        caption = self._load_target(idx, ["original_caption", "caption"])
        data = self.processor(
            images=image, text=caption,
            return_tensors="pt", truncation=True,
            padding="max_length", max_length=self.new_max_token
        )

        # Foreground: salient region on a white background + salient clauses
        fore_image = self._load_image(idx, ["hard_white_bg"])
        
        try:
            fore_caption = self._extract_salient_clauses_v2(caption, self.data_list[idx]['T_salient'])
        except Exception:
            fore_caption = caption

        # Background: salient region removed + non-salient clauses
        background_caption = self._extract_salient_clauses_v2(caption, self.data_list[idx]['T_non_salient'])
        background_image = self.extract_bg_pil(self.data_list[idx]['original_filename'], self.data_list[idx]['mask'])

        fore_data = self.processor(
                images=fore_image, text=fore_caption,
                return_tensors="pt", truncation=True,
                padding="max_length", max_length=self.new_max_token
        )

        background_data = self.processor(
                images=background_image, text=background_caption,
                return_tensors="pt", truncation=True,
                padding="max_length", max_length=self.new_max_token
        )

        return data.pixel_values[0], data.input_ids[0], fore_data.pixel_values[0], fore_data.input_ids[0], \
            background_data.pixel_values[0], background_data.input_ids[0]


def clip_loss(sim):
    gt = torch.arange(len(sim), dtype=torch.long, device=sim.device)
    return (F.cross_entropy(sim, gt) + F.cross_entropy(sim.t(), gt)) / 2.0


def main(args):
    fabric = L.Fabric(
        accelerator="cuda",
        devices=1,
        strategy="auto",
        precision="bf16-mixed"
    )

    fabric.launch()
    fabric.seed_everything(args.seed + fabric.global_rank)

    if fabric.global_rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)

    with open(args.dataset) as f:
        train_list = json.load(f)

    with fabric.device:
        processor = transformers.AutoProcessor.from_pretrained(args.model)
        # Load in FP32; Fabric handles mixed precision.
        model = transformers.CLIPModel.from_pretrained(args.model)
        longclip_pos_embeddings(model, args.new_max_token)
        print_trainable_parameters(fabric, model)
        dataset_train = DLoader(train_list, processor, args.new_max_token, fore_type=args.white_bg_type)

    train_loader = torch.utils.data.DataLoader(
        dataset_train, batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
        shuffle=True,
    )

    train_loader = fabric.setup_dataloaders(train_loader)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.init_lr, weight_decay=args.weight_decay)
    model, optimizer = fabric.setup(model, optimizer)

    start_epoch = 0
    start_iter = 0

    resume_arg = (args.resume or "").strip()
    if resume_arg.lower() in {"", "none", "off", "false", "no"}:
        resume_path = None
    elif resume_arg.lower() in {"auto", "latest"}:
        resume_path = find_auto_resume_path(args)
    else:
        resume_path = resume_arg

    if resume_path is not None:
        if not os.path.isfile(resume_path):
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")

        ckpt = torch.load(resume_path, map_location="cpu")

        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            _load_model_state_dict(model, ckpt["model_state_dict"])

            if "optimizer_state_dict" in ckpt:
                try:
                    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                except Exception as e:
                    fabric.print(f"[WARN] Failed to load optimizer state, continue without it: {e}")

            start_epoch = int(ckpt.get("epoch", -1)) + 1
            default_iter = max(start_epoch, 0) * len(train_loader)
            start_iter = int(ckpt.get("global_iter", default_iter))
        elif isinstance(ckpt, dict):
            # Weights-only file.
            _load_model_state_dict(model, ckpt)
            saved_epoch = _extract_epoch_from_weight(resume_path, args)
            if saved_epoch is not None:
                start_epoch = saved_epoch
                start_iter = saved_epoch * len(train_loader)
            fabric.print(
                "[WARN] Resumed from weights-only checkpoint; optimizer state is unavailable."
            )
        else:
            raise ValueError(f"Unsupported checkpoint format: {resume_path}")

        fabric.print(
            f"Resumed from {resume_path}. start_epoch={start_epoch}, start_iter={start_iter}"
        )

    train(
        fabric,
        model,
        optimizer,
        train_loader,
        args,
        start_epoch=start_epoch,
        start_iter=start_iter,
    )


def train(
    fabric: L.Fabric,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    train_loader,
    args,
    start_epoch: int = 0,
    start_iter: int = 0,
) -> None:

    iter = start_iter
    total_iter = len(train_loader) * args.epochs

    start_time = time.time()

    if fabric.global_rank == 0:
        wandb.init(project=args.wandb_name, config=args)

    if start_epoch >= args.epochs:
        fabric.print(
            f"start_epoch={start_epoch} >= total epochs={args.epochs}. Nothing to train."
        )
        return

    for epoch in range(start_epoch, args.epochs):
        epoch_loss = 0.0
        for i, samples in enumerate(train_loader):

            # Cosine LR
            lr = (args.init_lr - args.min_lr) * 0.5 * (1.0 + math.cos(math.pi * iter / total_iter)) + args.min_lr
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            image, text, fore_image, fore_text, back_image, back_text = samples
            images_cat = torch.cat((image, fore_image, back_image), dim=0)
            texts_cat = torch.cat((text, fore_text, back_text), dim=0)
            outputs = model(pixel_values=images_cat, input_ids=texts_cat)

            bs = image.shape[0]
            eps = 1e-8
            image_embeds_all, text_embeds_all = outputs.image_embeds, outputs.text_embeds
            org_image_embeds = image_embeds_all[0:bs]
            fore_image_embeds = image_embeds_all[bs:2 * bs]
            back_image_embeds = image_embeds_all[2 * bs:3 * bs]
            org_text_embeds, fore_text_embeds, back_text_embeds = torch.chunk(text_embeds_all, 3)

            x_i = batch_align(fabric, F.normalize(org_image_embeds))
            x_t = batch_align(fabric, F.normalize(org_text_embeds))
            foreground_i = batch_align(fabric, F.normalize(fore_image_embeds, eps=eps))
            foreground_t = batch_align(fabric, F.normalize(fore_text_embeds, eps=eps))
            background_i = batch_align(fabric, F.normalize(back_image_embeds, eps=eps))
            background_t = batch_align(fabric, F.normalize(back_text_embeds, eps=eps))

            logit_scale_main = model.logit_scale.exp()
            logit_scale_aux = logit_scale_main.detach()

            # ---- CLIP loss on the original image-text pairs ---- #
            sim = logit_scale_main * x_i @ x_t.t()
            loss_ori = clip_loss(sim)

            # ---- L_f: foreground image <-> salient text ---- #
            loss_foreground = clip_loss(logit_scale_aux * (foreground_i @ foreground_t.t()))

            # ---- L_c: consistency between original and foreground image embeddings ---- #
            loss_rf = torch.tensor(0.0, device=fabric.device)
            if args.lambda_consistency >= 0:
                loss_rf = F.cosine_embedding_loss(
                    F.normalize(org_image_embeds + eps, dim=-1),
                    F.normalize(fore_image_embeds + eps, dim=-1),
                    torch.ones(1, device=fabric.device)
                )

            # ---- L_b: background image <-> non-salient text ---- #
            loss_background = torch.tensor(0.0, device=fabric.device)
            if args.lambda_background >= 0:
                loss_background = clip_loss(logit_scale_aux * (background_i @ background_t.t()))

            # A loss term is disabled when its lambda is negative.
            loss = loss_ori + loss_foreground * args.lambda_foreground
            if args.lambda_consistency >= 0:
                loss = loss + loss_rf * args.lambda_consistency
            if args.lambda_background >= 0:
                loss = loss + loss_background * args.lambda_background

            epoch_loss += loss.item()

            fabric.backward(loss)
            optimizer.step()

            # Clamp logit_scale (log of the inverse temperature).
            with torch.no_grad():
                if hasattr(model, "logit_scale"):
                    model.logit_scale.data.clamp_(0, 3.5)

            optimizer.zero_grad()

            fabric.print(f"epoch {epoch} iter {iter} ({(iter/total_iter)*100:.4f}%) lr {lr:.6f} loss {loss.item():.4f} \
                        loss_ori {loss_ori.item():.4f} loss_foreground {loss_foreground.item():.4f} \
                        loss_consistency {loss_rf.item():.4f} \
                        loss_background {loss_background.item():.4f}"
            )

            if fabric.global_rank == 0:
                wandb.log({
                    "iter": iter,
                    "lr": lr,
                    "loss": loss.item(),
                    "loss_ori": loss_ori.item(),
                    "loss_foreground": loss_foreground.item(),
                    "loss_consistency": loss_rf.item(),
                    "loss_background": loss_background.item(),
                    "epoch": epoch,
                    "progress": (iter / total_iter) * 100,
                    "batch_size": args.batch_size,
                    "logit_scale": logit_scale_main.item(),
                    "logit_scale_aux": logit_scale_aux.item(),
                })

            iter += 1

        avg_epoch_loss = epoch_loss / len(train_loader)
        if fabric.global_rank == 0:
            wandb.log({
                "epoch": epoch,
                "avg_epoch_loss": avg_epoch_loss,
            })

        fabric.barrier()

        # Only the final-epoch weights are saved, on rank 0.
        if fabric.global_rank == 0 and (epoch + 1) == args.epochs:
            cpu_state_dict = {k: v.cpu() for k, v in model.state_dict().items()}
            save_path = get_weight_path(args, epoch)
            torch.save(cpu_state_dict, save_path)
            fabric.print(f"Model saved to {save_path}")

        fabric.barrier()

    total_time = time.time() - start_time
    fabric.print(f'Total training time: {total_time} seconds')


def get_args_parser():
    parser = argparse.ArgumentParser('CLIP Training', add_help=False)
    parser.add_argument('--batch_size', default=16, type=int,
                        help='Batch size per GPU')
    parser.add_argument('--epochs', default=10, type=int)
    parser.add_argument('--image_size', default=224, type=int)
    parser.add_argument('--new_max_token', default=248, type=int)
    parser.add_argument('--dataset', default='data/train/DOCCI_train.json', type=str)
    parser.add_argument('--model', default='openai/clip-vit-base-patch16', type=str)
    parser.add_argument('--weight_decay', type=float, default=0.05)
    parser.add_argument('--init_lr', type=float, default=1e-5, metavar='LR')
    parser.add_argument('--min_lr', type=float, default=0, metavar='LR')
    parser.add_argument('--output_dir', default='output',
                        help='path where to save, empty for no saving')
    parser.add_argument('--resume', default='auto', type=str,
                        help='resume checkpoint path; "auto" finds latest under output_dir; "none" disables resume')
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--num_workers', default=8, type=int)
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)
    parser.add_argument('--lambda_foreground', type=float, default=0.5)
    parser.add_argument('--lambda_consistency', type=float, default=0.5)
    parser.add_argument('--lambda_background', type=float, default=0.5)
    parser.add_argument('--white_bg_type', type=str, default='hard', choices=['hard', 'soft'])
    parser.add_argument('--wandb_name', type=str, default='hard')
    # Kept so existing launch scripts that pass these flags still work; not used.
    parser.add_argument('--save_interval', default=1, type=int)
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')

    return parser


if __name__ == "__main__":
    args = get_args_parser().parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    print("----------- Hyperparameters -----------")
    for arg, value in vars(args).items():
        print(f"{arg}: {value}")
    print("---------------------------------------")

    main(args)
