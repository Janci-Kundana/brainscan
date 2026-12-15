"""Run a small local CPU check on all seven trained models."""
import os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
os.environ["HF_HUB_OFFLINE"] = "1"
import torch
from src.data.dataset import BrainMRIDataset
from src.data.preprocessing import build_transforms
from src.models.kaggle_models import build_kaggle_model, list_kaggle_models

torch.set_num_threads(min(4, torch.get_num_threads()))
with torch.inference_mode():
    for name in list_kaggle_models():
        path = Path(f"checkpoints/kaggle_{name}_unique_clean_s42_f0_best.pt")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        cfg = ck["config"]["model"]
        channels = cfg["in_channels"]
        model = build_kaggle_model(name, num_classes=4, in_channels=channels,
                                  pretrained=False, dropout=cfg["dropout"])
        model.load_state_dict(ck["state_dict"], strict=True)
        model.eval()
        data = BrainMRIDataset(
            manifest_path="data/manifests/dataset_manifest.csv",
            split_path="data/manifests/splits_kaggle_unique_clean.csv",
            split="test", fold=0, dataset_filter="kaggle",
            transform=build_transforms("test", in_channels=channels,
                                       mean=ck["norm_mean"], std=ck["norm_std"]))
        if len(data) != 408 or ck["model_name"] != name:
            raise ValueError(f"Unexpected split or checkpoint for {name}")
        image, _, image_id = data[0]
        p = model(image.unsqueeze(0)).softmax(dim=1)
        if p.shape != (1, 4) or not torch.isfinite(p).all():
            raise ValueError(f"Invalid output for {name}")
        print(f"PASS {name} | {image_id} | {ck['class_names'][p.argmax().item()]}")
        del model, ck
