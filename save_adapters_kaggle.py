"""
RUN THIS AS ONE CELL IN YOUR KAGGLE NOTEBOOK.

Rebuilds the PEFT model, loads your trained checkpoint, and saves ONLY the
adapters + the multiple-choice head (~5 MB) — then zips them so you can
download the folder and commit it to GitHub. No Hugging Face account needed.
"""

import shutil
import torch
from pathlib import Path
from transformers import AutoModelForMultipleChoice
from peft import LoraConfig, TaskType, get_peft_model

BASE_MODEL = "distilbert-base-uncased"
CKPT = Path("/kaggle/working/best_lora.pt")        # your saved checkpoint
OUT = Path("/kaggle/working/adapters")

# rebuild exactly the model the checkpoint came from
base = AutoModelForMultipleChoice.from_pretrained(BASE_MODEL)
model = get_peft_model(base, LoraConfig(
    task_type=TaskType.FEATURE_EXTRACTION,
    r=16, lora_alpha=32, lora_dropout=0.1,
    target_modules=["q_lin", "v_lin"],
    modules_to_save=["pre_classifier", "classifier"],
))

state = torch.load(CKPT, map_location="cpu")["model_state_dict"]
missing, unexpected = model.load_state_dict(state, strict=False)

lora_missing = [k for k in missing if "lora_" in k]
assert not lora_missing, f"LoRA weights did not load: {lora_missing[:5]}"
print("checkpoint loaded OK")

model.save_pretrained(OUT)
shutil.make_archive("/kaggle/working/adapters", "zip", OUT)

print("files:", sorted(p.name for p in OUT.iterdir()))
print("size :", round(sum(p.stat().st_size for p in OUT.rglob("*")) / 1e6, 2), "MB")
print("\nNow download /kaggle/working/adapters.zip from the Kaggle output panel.")
