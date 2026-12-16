# eval_retrieval.py — image<->text retrieval evaluation (R@1/5/10/25/50)

import argparse
import json
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import lightning as L
import torch
import torch.nn.functional as F
import transformers
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from utils.func import longclip_pos_embeddings

MODEL_ALIASES = {
    'B': 'openai/clip-vit-base-patch16',
    'L': 'openai/clip-vit-large-patch14',
    'L-336': 'openai/clip-vit-large-patch14-336',
    'G': 'laion/CLIP-ViT-bigG-14-laion2B-39B-b160k',
}


class QueryLoader(Dataset):
    def __init__(self, data_list, processor, new_max_token_length):
        self.data_list = data_list
        self.processor = processor
        self.new_max_token_length = new_max_token_length

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        item = self.data_list[idx]
        path = item["original_filename"]
        if not os.path.exists(path):
            raise FileNotFoundError(f"No such file: {path}")
        image = Image.open(path).convert("RGB")
        caption = item["original_caption"]
        data = self.processor(images=image, text=caption, return_tensors="pt", truncation=True,
                              padding="max_length", max_length=self.new_max_token_length)
        return data.pixel_values[0], data.input_ids[0]


def load_checkpoint(model, ckpt_path):
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint file specified by --ckpt was not found: {ckpt_path}")
    checkpoint_data = torch.load(ckpt_path, map_location="cpu")
    if isinstance(checkpoint_data, dict) and 'model_state_dict' in checkpoint_data:
        state_dict = checkpoint_data['model_state_dict']
    else:
        state_dict = checkpoint_data
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    print(f"Loaded checkpoint: {ckpt_path} "
          f"(missing keys: {len(missing_keys)}, unexpected keys: {len(unexpected_keys)})")
    if missing_keys:
        print(f"  First 5 missing keys: {missing_keys[:5]}")
    if unexpected_keys:
        print(f"  First 5 unexpected keys: {unexpected_keys[:5]}")


def main(args):
    fabric = L.Fabric(
        accelerator="cuda",
        devices=1,
        precision="bf16-mixed"
    )
    fabric.launch()
    fabric.seed_everything(1337 + fabric.global_rank)

    model_name_hf = MODEL_ALIASES.get(args.model, args.model)
    print(f"Model: {model_name_hf}")

    processor = transformers.AutoProcessor.from_pretrained(model_name_hf)
    model = transformers.AutoModel.from_pretrained(model_name_hf, attn_implementation="eager").bfloat16()
    longclip_pos_embeddings(model, args.new_max_token)

    if args.zero_shot:
        print("Zero-shot evaluation with the pre-trained weights.")
        if args.ckpt:
            print(f"--zero_shot is set, ignoring --ckpt '{args.ckpt}'.")
    else:
        load_checkpoint(model, args.ckpt)

    model = model.to(fabric.device)
    model.eval()

    if not os.path.exists(args.dataset):
        raise FileNotFoundError(f"Test JSON not found: {args.dataset}")
    with open(args.dataset, 'r', encoding='utf-8') as f:
        query_list_content = json.load(f)

    query_dataset = QueryLoader(query_list_content, processor, args.new_max_token)
    query_loader = DataLoader(query_dataset, num_workers=args.eval_num_workers, batch_size=args.eval_batch_size,
                              shuffle=False, drop_last=False, pin_memory=True)

    test(fabric, model, query_loader)


@torch.no_grad()
def test(fabric: L.Fabric, model: torch.nn.Module, query_loader) -> None:
    fabric.print("Testing ...")

    all_image_embeds_list = []
    all_text_embeds_list = []

    for image_pixels, input_ids in query_loader:
        image_pixels = image_pixels.to(fabric.device)
        input_ids = input_ids.to(fabric.device)

        outputs = model(pixel_values=image_pixels, input_ids=input_ids)

        all_image_embeds_list.append(F.normalize(outputs.image_embeds).cpu())
        all_text_embeds_list.append(F.normalize(outputs.text_embeds).cpu())

    images_tensor = torch.cat(all_image_embeds_list, dim=0).to(fabric.device)
    texts_tensor = torch.cat(all_text_embeds_list, dim=0).to(fabric.device)

    fabric.print(f"Total images for eval: {images_tensor.shape[0]}, Total texts for eval: {texts_tensor.shape[0]}")

    # Row i of the similarity matrix is image i; its ground-truth caption is text i.
    similarity = torch.mm(images_tensor, texts_tensor.t())
    i2t_scores = similarity
    t2i_scores = similarity.t()

    num_samples = images_tensor.shape[0]
    ground_truth = torch.arange(num_samples, device=fabric.device).long()

    i2t_sorted_indices = torch.argsort(i2t_scores, dim=1, descending=True)
    i2t_ranks = (i2t_sorted_indices == ground_truth[:, None]).nonzero(as_tuple=True)[1]

    t2i_sorted_indices = torch.argsort(t2i_scores, dim=1, descending=True)
    t2i_ranks = (t2i_sorted_indices == ground_truth[:, None]).nonzero(as_tuple=True)[1]

    ks = (1, 5, 10, 25, 50)
    recall_i2t = {k: (i2t_ranks < k).float().mean().item() * 100 for k in ks}
    recall_t2i = {k: (t2i_ranks < k).float().mean().item() * 100 for k in ks}

    fabric.print("Text-to-Image: " + " & ".join(f"R@{k} {recall_t2i[k]:.2f}" for k in ks))
    fabric.print("Image-to-Text: " + " & ".join(f"R@{k} {recall_i2t[k]:.2f}" for k in ks))


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")

    parser = argparse.ArgumentParser(description="CLIP Model Evaluation for Image-Text Retrieval")
    parser.add_argument("--dataset", type=str, required=True,
                        help="Path to a test JSON list of {original_filename, original_caption}.")
    parser.add_argument('--new_max_token', default=248, type=int,
                        help="Maximum token length for text model, consistent with training.")
    parser.add_argument("--model", type=str, default='B',
                        help="Model alias ('B' = CLIP ViT-B/16, 'L', 'L-336', 'G') or a HuggingFace model name/path.")
    parser.add_argument("--ckpt", type=str, default='',
                        help="Path to the fine-tuned model checkpoint (.pth file). Not used if --zero_shot is active.")
    parser.add_argument("--zero_shot", action="store_true",
                        help="Perform zero-shot evaluation with the pre-trained model (ignores --ckpt).")
    parser.add_argument('--eval_batch_size', default=32, type=int, help='Batch size for evaluation.')
    parser.add_argument('--eval_num_workers', default=8, type=int, help='Number of workers for evaluation dataloader.')

    args = parser.parse_args()

    if not args.zero_shot and not args.ckpt:
        parser.error("Please specify a checkpoint path with --ckpt OR use the --zero_shot flag for zero-shot evaluation.")

    main(args)
