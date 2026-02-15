"""
Beaker Volume Detection (Florence-2 + Qwen2.5-VL) fine-tuning + evaluation + Gradio demo.

Install (recommended):
  pip install -U datasets accelerate peft bitsandbytes scikit-learn gradio pillow tqdm numpy
  pip install -U git+https://github.com/huggingface/transformers

Auth:
  export HF_TOKEN="YOUR_HF_TOKEN"

Run:
  python beaker_volume_project.py prepare --dataset_id yusufbukarmaina/Beakers1
  python beaker_volume_project.py train_florence2 --data_dir artifacts/splits
  python beaker_volume_project.py train_qwen25 --data_dir artifacts/splits --qwen_model_id Qwen/Qwen2.5-VL-7B-Instruct
  python beaker_volume_project.py eval --data_dir artifacts/splits
  python beaker_volume_project.py demo
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tqdm import tqdm

from datasets import Dataset, DatasetDict, concatenate_datasets, load_dataset, load_from_disk


# -----------------------------
# Parsing
# -----------------------------
ML_REGEX = re.compile(r"(\d+(?:\.\d+)?)\s*(?:m[lL]|ML)\b")
CAP_REGEX = re.compile(r"\b(100|250)\s*(?:m[lL]|ML)\b", re.IGNORECASE)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_rgb(img: Image.Image) -> Image.Image:
    return img.convert("RGB") if img.mode != "RGB" else img


def safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def infer_filename(example: Dict[str, Any], fallback: str) -> str:
    img = example.get("image")
    if isinstance(img, dict) and img.get("path"):
        return Path(img["path"]).name
    if hasattr(img, "filename") and img.filename:
        return Path(img.filename).name
    for k in ("file_name", "filename", "path", "image_path"):
        if example.get(k):
            return Path(str(example[k])).name
    return fallback


def parse_volume_ml_from_text(s: str) -> Optional[float]:
    if not s:
        return None
    m = ML_REGEX.search(s)
    return float(m.group(1)) if m else None


def parse_capacity_ml_from_text(s: str) -> Optional[int]:
    if not s:
        return None
    m = CAP_REGEX.search(s)
    return int(m.group(1)) if m else None


def format_answer_ml(v: float) -> str:
    if abs(v - round(v)) < 1e-6:
        return f"{int(round(v))}mL"
    return f"{v:.1f}mL"


def question_text(capacity_ml: Optional[int]) -> str:
    if capacity_ml in (100, 250):
        return (
            f"The beaker capacity is {capacity_ml}mL. "
            "What is the liquid volume in the beaker? Answer ONLY like '33mL'."
        )
    return "What is the liquid volume in the beaker? Answer ONLY like '33mL'."


# -----------------------------
# Paths / artifacts
# -----------------------------
@dataclass(frozen=True)
class Artifacts:
    root: Path
    splits_dir: Path
    test_images_dir: Path
    test_zip: Path
    test_labels_csv: Path


def artifacts(out_dir: Path) -> Artifacts:
    root = out_dir
    return Artifacts(
        root=root,
        splits_dir=root / "splits",
        test_images_dir=root / "test_images",
        test_zip=root / "test_images.zip",
        test_labels_csv=root / "test_labels.csv",
    )


# -----------------------------
# Dataset loading + splitting
# -----------------------------
def load_any_hf_dataset(dataset_id: str, token: Optional[str]) -> Dataset:
    ds = load_dataset(dataset_id, token=token)
    if isinstance(ds, DatasetDict):
        if len(ds) == 1 and "train" in ds:
            return ds["train"]
        return concatenate_datasets([ds[k] for k in ds.keys()])
    return ds  # type: ignore[return-value]


def add_labels(ds: Dataset) -> Dataset:
    def _map_fn(ex: Dict[str, Any], idx: int) -> Dict[str, Any]:
        fname = infer_filename(ex, fallback=f"{idx:06d}.jpg")
        vol = parse_volume_ml_from_text(fname)
        if vol is None:
            raise ValueError(
                f"Could not parse mL from filename: {fname}. "
                "Expected pattern like '33mL' somewhere in the filename."
            )
        cap = parse_capacity_ml_from_text(fname)
        return {"volume_ml": float(vol), "capacity_ml": cap, "source_filename": fname}

    return ds.map(_map_fn, with_indices=True)


def split_70_15_15(ds: Dataset, seed: int) -> DatasetDict:
    tmp = ds.train_test_split(test_size=0.30, seed=seed)
    train_ds = tmp["train"]
    rest = tmp["test"].train_test_split(test_size=0.50, seed=seed)
    return DatasetDict(train=train_ds, validation=rest["train"], test=rest["test"])


def export_test_zip(test_ds: Dataset, art: Artifacts) -> None:
    if art.test_images_dir.exists():
        shutil.rmtree(art.test_images_dir)
    safe_mkdir(art.test_images_dir)

    with open(art.test_labels_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "volume_ml", "capacity_ml"])

        for i in tqdm(range(len(test_ds)), desc="Exporting test images"):
            ex = test_ds[i]
            img = ensure_rgb(ex["image"])
            fname = Path(ex["source_filename"]).name
            out_path = art.test_images_dir / fname
            img.save(out_path, format="JPEG", quality=95)
            w.writerow([fname, float(ex["volume_ml"]), ex.get("capacity_ml", "") or ""])

    if art.test_zip.exists():
        art.test_zip.unlink()

    base = str(art.test_zip).replace(".zip", "")
    if Path(base).exists():
        shutil.rmtree(base)

    shutil.make_archive(base_name=base, format="zip", root_dir=str(art.test_images_dir))


def cmd_prepare(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    art = artifacts(out_dir)
    safe_mkdir(art.root)

    token = args.hf_token or os.getenv("HF_TOKEN")
    ds = load_any_hf_dataset(args.dataset_id, token=token)

    if "image" not in ds.column_names:
        raise ValueError(f"Dataset must contain an 'image' column. Found: {ds.column_names}")

    ds = add_labels(ds)
    splits = split_70_15_15(ds, seed=args.seed)

    if art.splits_dir.exists():
        shutil.rmtree(art.splits_dir)
    splits.save_to_disk(str(art.splits_dir))

    export_test_zip(splits["test"], art)

    print("\nDONE")
    print(f"Splits saved: {art.splits_dir}")
    print(f"Test images folder: {art.test_images_dir}")
    print(f"Test ZIP for demo download: {art.test_zip}")
    print(f"Test labels CSV: {art.test_labels_csv}")


# -----------------------------
# Florence-2 fine-tune + inference (matches HF blog training style)
# -----------------------------
def load_florence(model_id_or_dir: str, revision: Optional[str]) -> Tuple[Any, Any, torch.device]:
    from transformers import AutoModelForCausalLM, AutoProcessor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kw = {"trust_remote_code": True}
    if revision:
        kw["revision"] = revision

    model = AutoModelForCausalLM.from_pretrained(model_id_or_dir, **kw).to(device)
    processor = AutoProcessor.from_pretrained(model_id_or_dir, **kw)

    vt = getattr(model, "vision_tower", None)
    if vt is not None:
        for p in vt.parameters():
            p.requires_grad_(False)

    return model, processor, device


class FlorenceVolumeTorchDataset(torch.utils.data.Dataset):
    def __init__(self, ds: Dataset):
        self.ds = ds

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> Tuple[str, str, Image.Image]:
        ex = self.ds[idx]
        img = ensure_rgb(ex["image"])
        cap = ex.get("capacity_ml", None)
        q = "<VOLUME>" + question_text(cap)
        a = format_answer_ml(float(ex["volume_ml"]))
        return q, a, img


def florence_collate(processor: Any, device: torch.device, batch: List[Tuple[str, str, Image.Image]]):
    questions, answers, images = zip(*batch)
    inputs = processor(text=list(questions), images=list(images), return_tensors="pt", padding=True).to(device)
    return inputs, list(answers)


@torch.no_grad()
def florence_predict_one(model: Any, processor: Any, device: torch.device, image: Image.Image) -> str:
    prompt = "<VOLUME>" + question_text(None)
    img = ensure_rgb(image)
    inputs = processor(text=prompt, images=img, return_tensors="pt").to(device)
    gen_ids = model.generate(
        input_ids=inputs["input_ids"],
        pixel_values=inputs["pixel_values"],
        max_new_tokens=16,
        num_beams=3,
    )
    out = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
    v = parse_volume_ml_from_text(out)
    return format_answer_ml(v) if v is not None else out


def cmd_train_florence2(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    splits = load_from_disk(str(Path(args.data_dir)))
    assert isinstance(splits, DatasetDict)

    out_dir = Path(args.out_dir)
    safe_mkdir(out_dir)

    model, processor, device = load_florence(args.florence_model_id, args.florence_revision)

    train_ds = FlorenceVolumeTorchDataset(splits["train"])
    val_ds = FlorenceVolumeTorchDataset(splits["validation"])

    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=lambda b: florence_collate(processor, device, b),
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=lambda b: florence_collate(processor, device, b),
    )

    from transformers import AdamW, get_scheduler

    optimizer = AdamW(model.parameters(), lr=args.lr)
    total_steps = args.epochs * len(train_loader)
    scheduler = get_scheduler("linear", optimizer=optimizer, num_warmup_steps=0, num_training_steps=total_steps)

    best_val = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0

        for inputs, answers in tqdm(train_loader, desc=f"Florence train {epoch}/{args.epochs}"):
            labels = processor.tokenizer(
                text=answers,
                return_tensors="pt",
                padding=True,
                return_token_type_ids=False,
            ).input_ids.to(device)

            out = model(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                labels=labels,
            )
            loss = out.loss

            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            train_loss += float(loss.item())

        avg_train = train_loss / max(1, len(train_loader))
        print(f"\nEpoch {epoch} avg train loss: {avg_train:.6f}")

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, answers in tqdm(val_loader, desc=f"Florence val {epoch}/{args.epochs}"):
                labels = processor.tokenizer(
                    text=answers,
                    return_tensors="pt",
                    padding=True,
                    return_token_type_ids=False,
                ).input_ids.to(device)
                out = model(input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"], labels=labels)
                val_loss += float(out.loss.item())

        avg_val = val_loss / max(1, len(val_loader))
        print(f"Epoch {epoch} avg val loss: {avg_val:.6f}\n")

        if avg_val < best_val:
            best_val = avg_val
            model.save_pretrained(str(out_dir))
            processor.save_pretrained(str(out_dir))
            print(f"Saved best Florence-2 -> {out_dir} (val loss={best_val:.6f})")


# -----------------------------
# Qwen2.5-VL LoRA fine-tune + inference
# -----------------------------
def load_qwen_base(model_id: str, use_4bit: bool, dtype: str, attn_impl: Optional[str]) -> Tuple[Any, Any]:
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    torch_dtype = {"auto": "auto", "fp16": torch.float16, "bf16": torch.bfloat16}[dtype]
    qconf = None

    if use_4bit:
        qconf = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map="auto",
        attn_implementation=attn_impl,
        quantization_config=qconf,
    )
    processor = AutoProcessor.from_pretrained(model_id)
    return model, processor


def is_peft_adapter_dir(p: Path) -> bool:
    return (p / "adapter_config.json").exists()


def load_qwen_for_infer(model_dir_or_adapter: str, fallback_base_id: str) -> Tuple[Any, Any]:
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    p = Path(model_dir_or_adapter)
    if p.exists() and is_peft_adapter_dir(p):
        from peft import PeftModel

        base_id = fallback_base_id
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(base_id, torch_dtype="auto", device_map="auto")
        model = PeftModel.from_pretrained(model, model_dir_or_adapter)
        processor = AutoProcessor.from_pretrained(base_id)
        model.eval()
        return model, processor

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_dir_or_adapter, torch_dtype="auto", device_map="auto")
    processor = AutoProcessor.from_pretrained(model_dir_or_adapter)
    model.eval()
    return model, processor


def attach_lora(model: Any, r: int, alpha: int, dropout: float) -> Any:
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    return get_peft_model(model, cfg)


class QwenVolumeDataset(torch.utils.data.Dataset):
    def __init__(self, ds: Dataset):
        self.ds = ds

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ex = self.ds[idx]
        return {
            "image": ensure_rgb(ex["image"]),
            "volume_ml": float(ex["volume_ml"]),
            "capacity_ml": ex.get("capacity_ml", None),
        }


class QwenCollator:
    def __init__(self, processor: Any):
        self.processor = processor

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        images = [f["image"] for f in features]
        full_texts: List[str] = []
        prompt_lens: List[int] = []

        for f in features:
            cap = f.get("capacity_ml", None)
            q = question_text(cap)
            a = format_answer_ml(float(f["volume_ml"]))

            user_msg = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]},
            ]
            full_msg = user_msg + [{"role": "assistant", "content": a}]

            prompt_text = self.processor.apply_chat_template(user_msg, tokenize=False, add_generation_prompt=True)
            full_text = self.processor.apply_chat_template(full_msg, tokenize=False, add_generation_prompt=False)

            plen = len(self.processor.tokenizer(prompt_text, add_special_tokens=False).input_ids)
            prompt_lens.append(plen)
            full_texts.append(full_text)

        batch = self.processor(text=full_texts, images=images, padding=True, return_tensors="pt")

        labels = batch["input_ids"].clone()
        for i, plen in enumerate(prompt_lens):
            labels[i, :plen] = -100
        if "attention_mask" in batch:
            labels = labels.masked_fill(batch["attention_mask"] == 0, -100)
        batch["labels"] = labels
        return batch


@torch.no_grad()
def qwen_predict_one(model: Any, processor: Any, image: Image.Image) -> str:
    img = ensure_rgb(image)
    q = question_text(None)
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]},
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=[img], padding=True, return_tensors="pt").to(model.device)

    out_ids = model.generate(**inputs, max_new_tokens=16, do_sample=False, num_beams=3)
    gen = out_ids[0][inputs["input_ids"].shape[1] :]
    txt = processor.batch_decode([gen], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()

    v = parse_volume_ml_from_text(txt)
    return format_answer_ml(v) if v is not None else txt


def cmd_train_qwen25(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    splits = load_from_disk(str(Path(args.data_dir)))
    assert isinstance(splits, DatasetDict)

    out_dir = Path(args.out_dir)
    safe_mkdir(out_dir)

    model, processor = load_qwen_base(args.qwen_model_id, args.use_4bit, args.qwen_dtype, args.qwen_attn_impl)

    if args.use_4bit:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(model)

    model = attach_lora(model, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)

    train_ds = QwenVolumeDataset(splits["train"])
    val_ds = QwenVolumeDataset(splits["validation"])
    collator = QwenCollator(processor)

    from transformers import TrainingArguments, Trainer

    targs = TrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        bf16=(args.qwen_dtype == "bf16"),
        fp16=(args.qwen_dtype == "fp16"),
        report_to=[],
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )
    trainer.train()

    trainer.save_model(str(out_dir))
    processor.save_pretrained(str(out_dir))
    print(f"Saved Qwen2.5-VL adapter -> {out_dir}")


# -----------------------------
# Evaluation (MAE / RMSE / R2)
# -----------------------------
def evaluate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mask = ~np.isnan(y_pred)
    if mask.sum() == 0:
        return {"mae": float("nan"), "rmse": float("nan"), "r2": float("nan"), "valid": 0, "invalid": int((~mask).sum())}
    yt = y_true[mask]
    yp = y_pred[mask]
    return {
        "mae": float(mean_absolute_error(yt, yp)),
        "rmse": float(math.sqrt(mean_squared_error(yt, yp))),
        "r2": float(r2_score(yt, yp)),
        "valid": int(mask.sum()),
        "invalid": int((~mask).sum()),
    }


def cmd_eval(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    splits = load_from_disk(str(Path(args.data_dir)))
    assert isinstance(splits, DatasetDict)

    test_ds = splits["test"]
    y_true = np.array([float(test_ds[i]["volume_ml"]) for i in range(len(test_ds))], dtype=np.float32)

    out_dir = Path(args.out_dir)
    safe_mkdir(out_dir)

    # Florence
    flor_pred = np.full((len(test_ds),), np.nan, dtype=np.float32)
    if args.florence_dir and Path(args.florence_dir).exists():
        f_model, f_proc, f_dev = load_florence(args.florence_dir, revision=None)
        f_model.eval()
        for i in tqdm(range(len(test_ds)), desc="Eval Florence-2"):
            txt = florence_predict_one(f_model, f_proc, f_dev, test_ds[i]["image"])
            v = parse_volume_ml_from_text(txt)
            flor_pred[i] = np.nan if v is None else float(v)

    # Qwen
    qwen_pred = np.full((len(test_ds),), np.nan, dtype=np.float32)
    if args.qwen_dir and Path(args.qwen_dir).exists():
        q_model, q_proc = load_qwen_for_infer(args.qwen_dir, fallback_base_id=args.qwen_base_id)
        for i in tqdm(range(len(test_ds)), desc="Eval Qwen2.5-VL"):
            txt = qwen_predict_one(q_model, q_proc, test_ds[i]["image"])
            v = parse_volume_ml_from_text(txt)
            qwen_pred[i] = np.nan if v is None else float(v)

    flor_m = evaluate_metrics(y_true, flor_pred)
    qwen_m = evaluate_metrics(y_true, qwen_pred)

    print("\nMETRICS (lower MAE/RMSE better; higher R2 better)")
    print(
        f"Florence-2: MAE={flor_m['mae']:.4f} RMSE={flor_m['rmse']:.4f} R2={flor_m['r2']:.4f} "
        f"(valid={flor_m['valid']} invalid={flor_m['invalid']})"
    )
    print(
        f"Qwen2.5-VL: MAE={qwen_m['mae']:.4f} RMSE={qwen_m['rmse']:.4f} R2={qwen_m['r2']:.4f} "
        f"(valid={qwen_m['valid']} invalid={qwen_m['invalid']})"
    )

    with open(out_dir / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "mae", "rmse", "r2", "valid", "invalid"])
        w.writerow(["florence2", flor_m["mae"], flor_m["rmse"], flor_m["r2"], flor_m["valid"], flor_m["invalid"]])
        w.writerow(["qwen25_vl", qwen_m["mae"], qwen_m["rmse"], qwen_m["r2"], qwen_m["valid"], qwen_m["invalid"]])

    print(f"\nSaved metrics -> {out_dir / 'metrics.csv'}")


# -----------------------------
# Gradio demo
# -----------------------------
def cmd_demo(args: argparse.Namespace) -> None:
    import gradio as gr

    flor_model = flor_proc = flor_dev = None
    q_model = q_proc = None

    flor_dir = Path(args.florence_dir)
    qwen_dir = Path(args.qwen_dir)
    test_zip = Path(args.test_zip)

    def ensure_loaded(choice: str) -> None:
        nonlocal flor_model, flor_proc, flor_dev, q_model, q_proc

        if choice in ("Florence-2", "Both") and flor_model is None:
            if not flor_dir.exists():
                raise gr.Error(f"Florence dir not found: {flor_dir}")
            flor_model, flor_proc, flor_dev = load_florence(str(flor_dir), revision=None)
            flor_model.eval()

        if choice in ("Qwen2.5-VL", "Both") and q_model is None:
            if not qwen_dir.exists():
                raise gr.Error(f"Qwen dir not found: {qwen_dir}")
            q_model, q_proc = load_qwen_for_infer(str(qwen_dir), fallback_base_id=args.qwen_base_id)

    def predict(image: Image.Image, choice: str) -> Tuple[str, str, str]:
        if image is None:
            return "Please upload an image.", "", ""
        ensure_loaded(choice)

        f_out = ""
        q_out = ""
        if choice in ("Florence-2", "Both"):
            assert flor_model and flor_proc and flor_dev
            f_out = florence_predict_one(flor_model, flor_proc, flor_dev, image)

        if choice in ("Qwen2.5-VL", "Both"):
            assert q_model and q_proc
            q_out = qwen_predict_one(q_model, q_proc, image)

        primary = f_out if choice == "Florence-2" else q_out if choice == "Qwen2.5-VL" else (q_out or f_out)
        return primary, f_out, q_out

    with gr.Blocks(title="Beaker Volume Detection") as demo:
        gr.Markdown("# Beaker Volume Detection (Florence-2 vs Qwen2.5-VL)")

        with gr.Row():
            with gr.Column():
                img_in = gr.Image(type="pil", label="Upload beaker image")
                choice = gr.Dropdown(["Qwen2.5-VL", "Florence-2", "Both"], value="Qwen2.5-VL", label="Model")
                btn = gr.Button("Predict")
                if test_zip.exists():
                    gr.File(value=str(test_zip), label="Download test_images.zip")
                else:
                    gr.Markdown("Run `prepare` to generate test_images.zip")

            with gr.Column():
                primary = gr.Textbox(label="Prediction (primary)", lines=1, placeholder="e.g., 33mL")
                flor_box = gr.Textbox(label="Florence-2 output", lines=1)
                qwen_box = gr.Textbox(label="Qwen2.5-VL output", lines=1)

        btn.click(fn=predict, inputs=[img_in, choice], outputs=[primary, flor_box, qwen_box])

    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", args.port)), share=False)


# -----------------------------
# CLI
# -----------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("prepare")
    sp.add_argument("--dataset_id", required=True)
    sp.add_argument("--out_dir", default="artifacts")
    sp.add_argument("--hf_token", default=None, help="Optional; otherwise uses env HF_TOKEN")
    sp.add_argument("--seed", type=int, default=42)

    sf = sub.add_parser("train_florence2")
    sf.add_argument("--data_dir", default="artifacts/splits")
    sf.add_argument("--out_dir", default="artifacts/florence2_ft")
    sf.add_argument("--florence_model_id", default="microsoft/Florence-2-base-ft")
    sf.add_argument("--florence_revision", default="refs/pr/6")
    sf.add_argument("--epochs", type=int, default=7)
    sf.add_argument("--batch_size", type=int, default=6)  # A100-friendly default
    sf.add_argument("--lr", type=float, default=1e-6)
    sf.add_argument("--seed", type=int, default=42)

    sq = sub.add_parser("train_qwen25")
    sq.add_argument("--data_dir", default="artifacts/splits")
    sq.add_argument("--out_dir", default="artifacts/qwen25_lora")
    sq.add_argument("--qwen_model_id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    sq.add_argument("--use_4bit", action="store_true")
    sq.add_argument("--qwen_dtype", choices=["auto", "fp16", "bf16"], default="bf16")
    sq.add_argument("--qwen_attn_impl", default=None)
    sq.add_argument("--epochs", type=int, default=2)
    sq.add_argument("--batch_size", type=int, default=1)
    sq.add_argument("--grad_accum", type=int, default=8)
    sq.add_argument("--lr", type=float, default=1e-4)
    sq.add_argument("--lora_r", type=int, default=8)
    sq.add_argument("--lora_alpha", type=int, default=16)
    sq.add_argument("--lora_dropout", type=float, default=0.05)
    sq.add_argument("--seed", type=int, default=42)

    se = sub.add_parser("eval")
    se.add_argument("--data_dir", default="artifacts/splits")
    se.add_argument("--florence_dir", default="artifacts/florence2_ft")
    se.add_argument("--qwen_dir", default="artifacts/qwen25_lora")
    se.add_argument("--qwen_base_id", default="Qwen/Qwen2.5-VL-7B-Instruct", help="Used if qwen_dir is PEFT adapter")
    se.add_argument("--out_dir", default="artifacts/eval")
    se.add_argument("--seed", type=int, default=42)

    sd = sub.add_parser("demo")
    sd.add_argument("--florence_dir", default="artifacts/florence2_ft")
    sd.add_argument("--qwen_dir", default="artifacts/qwen25_lora")
    sd.add_argument("--qwen_base_id", default="Qwen/Qwen2.5-VL-7B-Instruct", help="Used if qwen_dir is PEFT adapter")
    sd.add_argument("--test_zip", default="artifacts/test_images.zip")
    sd.add_argument("--port", type=int, default=7860)

    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.cmd == "prepare":
        cmd_prepare(args)
    elif args.cmd == "train_florence2":
        cmd_train_florence2(args)
    elif args.cmd == "train_qwen25":
        cmd_train_qwen25(args)
    elif args.cmd == "eval":
        cmd_eval(args)
    elif args.cmd == "demo":
        cmd_demo(args)
    else:
        raise ValueError(f"Unknown cmd: {args.cmd}")


if __name__ == "__main__":
    main()
