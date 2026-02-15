import torch
from tqdm import tqdm


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_mae = 0
    for batch in tqdm(loader, desc="Train"):
        batch = {k: v.to(device) for k, v in batch.items()}
        optimizer.zero_grad()
        preds = model(batch)
        loss = torch.nn.functional.l1_loss(preds, batch["target"])
        loss.backward()
        optimizer.step()
        total_mae += loss.item()
    return total_mae / len(loader)

@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    total_mae = 0
    for batch in tqdm(loader, desc="Val"):
        batch = {k: v.to(device) for k, v in batch.items()}
        preds = model(batch)
        total_mae += torch.nn.functional.l1_loss(preds, batch["target"]).item()
    return total_mae / len(loader)
