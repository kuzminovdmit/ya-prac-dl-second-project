import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image


def build_ingredient_vocab(ingredients_csv):
    df = pd.read_csv(ingredients_csv)
    raw2idx = {str(raw_id): i + 1 for i, raw_id in enumerate(df["id"])}
    return raw2idx


class DishDataset(Dataset):
    def __init__(self, df, images_dir, raw2idx, transform):
        self.df = df.reset_index(drop=True)
        self.images_dir = images_dir
        self.raw2idx = raw2idx
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(self.images_dir / str(row["dish_id"]) / "rgb.png").convert("RGB")
        
        ingr_ids = [self.raw2idx[rid] for rid in row["ingredients"].split(";") if rid in self.raw2idx]
        
        return {
            "image": self.transform(img),
            "ingredients": torch.tensor(ingr_ids, dtype=torch.long),
            "mass": torch.tensor([row["total_mass"]], dtype=torch.float32),
            "target": torch.tensor([row["total_calories"]], dtype=torch.float32)
        }

def collate_fn(batch):
    images = torch.stack([b["image"] for b in batch])
    mass = torch.stack([b["mass"] for b in batch])
    targets = torch.stack([b["target"] for b in batch])
    
    lengths = [b["ingredients"].numel() for b in batch]
    max_len = max(lengths)
    ingredients = torch.zeros(len(batch), max_len, dtype=torch.long)
    mask = torch.zeros(len(batch), max_len, dtype=torch.bool)
    
    for i, b in enumerate(batch):
        l = b["ingredients"].numel()
        ingredients[i, :l] = b["ingredients"]
        mask[i, :l] = True
            
    return {"image": images, "ingredients": ingredients, "ingr_mask": mask, "mass": mass, "target": targets}
