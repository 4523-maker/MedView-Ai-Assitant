import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from PIL import Image
from sklearn.metrics import roc_auc_score
import numpy as np
import torch.nn.functional as F
import pandas as pd

# =======================
# Load CSV files
# =======================
train_df = pd.read_csv("D:/project/train_split.csv")
val_df   = pd.read_csv("D:/project/val_split.csv")
test_df  = pd.read_csv("D:/project/test_split.csv")

# =======================
# Transforms
# =======================
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# =======================
# Dataset
# =======================
class XRayDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.classes = sorted(df["label"].unique())
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = self.df.loc[idx, "image_path"]
        label = self.df.loc[idx, "label"]

        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)

        return img, self.class_to_idx[label]

# =======================
# DataLoaders
# =======================
batch_size = 32

train_dataset = XRayDataset(train_df, transform=train_transform)
val_dataset   = XRayDataset(val_df, transform=val_test_transform)
test_dataset  = XRayDataset(test_df, transform=val_test_transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

print(train_dataset.class_to_idx)

num_classes = len(train_dataset.class_to_idx)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =======================
# Model (FIXED)
# =======================
model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

num_features = model.fc.in_features
model.fc = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(num_features, num_classes)
)

model = model.to(device)

# =======================
# Training setup
# =======================
criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

# =======================
# Early Stopping
# =======================
class EarlyStopping:
    def __init__(self, patience=5, mode="max"):
        self.patience = patience
        self.mode = mode
        self.best = None
        self.counter = 0

    def step(self, metric):
        if self.best is None:
            self.best = metric
            return False
        if (self.mode == "max" and metric > self.best) or \
           (self.mode == "min" and metric < self.best):
            self.best = metric
            self.counter = 0
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience

# =======================
# Train / Eval functions
# =======================
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for i, (imgs, labels) in enumerate(loader):
        if i == 0:
            print("First batch loaded, training started...")
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total

def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * imgs.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return running_loss / total, correct / total

def compute_macro_auc(model, loader, device, n_classes):
    model.eval()
    probs_list, labels_list = [], []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            probs = F.softmax(outputs, dim=1).cpu().numpy()
            probs_list.append(probs)
            labels_list.append(labels.numpy())

    probs_all = np.concatenate(probs_list, axis=0)
    labels_all = np.concatenate(labels_list, axis=0)
    labels_onehot = np.eye(n_classes)[labels_all]

    aucs = []
    for i in range(n_classes):
        try:
            aucs.append(roc_auc_score(labels_onehot[:, i], probs_all[:, i]))
        except ValueError:
            pass

    return np.mean(aucs) if aucs else 0.0

# =======================
# Training loop
# =======================
epochs = 20
best_val_auc = 0.0
early_stopper = EarlyStopping(patience=5, mode="max")

for epoch in range(epochs):
    print(f"\nEpoch {epoch+1}/{epochs} started...")
    
    train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
    val_loss, val_acc = evaluate(model, val_loader, criterion, device)
    val_auc = compute_macro_auc(model, val_loader, device, num_classes)

    print(f"Epoch {epoch+1}/{epochs} finished")
    print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
    print(f"  Val Loss:   {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val AUC: {val_auc:.4f}")

    if val_auc > best_val_auc:
        best_val_auc = val_auc
        torch.save(model.state_dict(), "best_resnet50.pth")

    if early_stopper.step(val_auc):
        print("Early stopping triggered.")
        break

# =======================
# Test
# =======================
model.load_state_dict(torch.load("best_resnet50.pth"))
test_loss, test_acc = evaluate(model, test_loader, criterion, device)
test_auc = compute_macro_auc(model, test_loader, device, num_classes)

print(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}, Test AUC: {test_auc:.4f}")
