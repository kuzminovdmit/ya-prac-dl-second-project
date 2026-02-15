from dataclasses import dataclass
from pathlib import Path

@dataclass
class Config:
    project_dir: Path = Path(".")
    data_dir: Path = project_dir / "data"
    images_dir: Path = data_dir / "images"
    save_path: Path = project_dir / "best_model.pt"
    
    seed: int = 42
    epochs: int = 15
    batch_size: int = 32
    lr: float = 3e-4
    img_size: int = 224
    backbone: str = "efficientnet_b0"
    ingr_emb_dim: int = 128
    mlp_hidden: int = 512
    dropout: float = 0.2
    device: str = "cuda"
