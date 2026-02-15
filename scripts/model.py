import torch
import torch.nn as nn
import timm

class CalorieRegressor(nn.Module):
    def __init__(self, num_ingredients, cfg):
        super().__init__()
        self.ingr_emb = nn.Embedding(num_ingredients + 1, cfg.ingr_emb_dim, padding_idx=0)
        
        self.img_model = timm.create_model(cfg.backbone, pretrained=True, num_classes=0)
        img_feat_dim = self.img_model.num_features
        
        self.regressor = nn.Sequential(
            nn.Linear(img_feat_dim + cfg.ingr_emb_dim + 1, cfg.mlp_hidden),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.mlp_hidden, 1)
        )

    def forward(self, batch):
        img_feat = self.img_model(batch["image"])
        
        ingr_feat = self.ingr_emb(batch["ingredients"]) # [B, L, D]
        mask = batch["ingr_mask"].unsqueeze(-1)
        ingr_feat = (ingr_feat * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        
        combined = torch.cat([img_feat, ingr_feat, batch["mass"]], dim=1)

        return self.regressor(combined)