import random
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import ConcatDataset, DataLoader, Subset
from torchvision import models, transforms
from torchvision.datasets import Flowers102

# ---------- PARAMETERS ----------
BATCH_SIZE     = 32
NUM_CLASSES    = 3
EPOCHS         = 10
LEARNING_RATE  = 1e-3
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------- TRANSFORMS ----------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225])
])

# ---------- CLASS MAPPING ----------
TARGET_CLASSES = ["wallflower", "water lily", "watercress"]
ALL_FLOWER_CLASSES = [
    "pink primrose", "hard-leaved pocket orchid", "canterbury bells", "sweet pea",
    "english marigold", "tiger lily", "moon orchid", "bird of paradise", "monkshood",
    "globe thistle", "snapdragon", "colt's foot", "king protea", "spear thistle",
    "yellow iris", "globe-flower", "purple coneflower", "peruvian lily",
    "balloon flower", "giant white arum lily", "fire lily", "pincushion flower",
    "fritillary", "red ginger", "grape hyacinth", "corn poppy",
    "prince of wales feathers", "stemless gentian", "artichoke", "sweet william",
    "carnation", "garden phlox", "love in the mist", "mexican aster",
    "alpine sea holly", "ruby-lipped cattleya", "cape flower", "great masterwort",
    "siam tulip", "lenten rose", "barbeton daisy", "daffodil", "sword lily",
    "poinsettia", "bolero deep blue", "wallflower",               
    "marigold", "buttercup", "oxeye daisy", "common dandelion",
    "petunia", "wild pansy", "primula", "sunflower", "pelargonium",
    "bishop of llandaff", "gaura", "geranium", "orange dahlia",
    "pink-yellow dahlia?", "cautleya spicata", "japanese anemone",
    "black-eyed susan", "silverbush", "californian poppy",
    "osteospermum", "spring crocus", "bearded iris", "windflower",
    "tree poppy", "gazania", "azalea", "water lily",              
    "rose", "thorn apple", "morning glory", "passion flower",
    "lotus", "toad lily", "anthurium", "frangipani", "clematis",
    "hibiscus", "columbine", "desert-rose", "tree mallow",
    "magnolia", "cyclamen ", "watercress",                      
    "canna lily", "hippeastrum ", "bee balm", "ball moss",
    "foxglove", "bougainvillea", "camellia", "mallow",
    "mexican petunia", "bromelia", "blanket flower",
    "trumpet creeper", "blackberry lily"
]

TARGET_INDICES = [ALL_FLOWER_CLASSES.index(c) for c in TARGET_CLASSES]
CLASS_TO_NEW_ID = {orig: new for new, orig in enumerate(TARGET_INDICES)}

root = Path("./data")
splits = ["train", "val", "test"]

tv_datasets = [Flowers102(root=str(root),
                          split=s,
                          transform=transform,    
                          download=True)
               for s in splits]

full_ds = ConcatDataset(tv_datasets)

idx_by_class = defaultdict(list)
offset = 0
for ds in tv_datasets:
    for i, lab in enumerate(ds._labels):        
        if lab in TARGET_INDICES:
            idx_by_class[lab].append(offset + i)
    offset += len(ds)

def stratified_split(idx_by_class, ratios=(0.25, 0.25, 0.5), seed=1337):
    r_train, r_val, r_test = ratios
    train_idx, val_idx, test_idx = [], [], []
    rnd = random.Random(seed)

    for pool in idx_by_class.values():
        pool = pool.copy(); rnd.shuffle(pool)
        n = len(pool)
        n_train = int(round(n * r_train))
        n_val   = int(round(n * r_val))

        train_idx += pool[:n_train]
        val_idx   += pool[n_train:n_train+n_val]
        test_idx  += pool[n_train+n_val:]

    rnd.shuffle(train_idx); rnd.shuffle(val_idx); rnd.shuffle(test_idx)
    return train_idx, val_idx, test_idx

train_i, val_i, test_i = stratified_split(idx_by_class,
                                          ratios=(0.25, 0.25, 0.50),
                                          seed=42)

train_set = Subset(full_ds, train_i)
val_set   = Subset(full_ds, val_i)
test_set  = Subset(full_ds, test_i)

# ---------- DATALOADERS ----------
train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE)
test_loader  = DataLoader(test_set,  batch_size=BATCH_SIZE)


def remap_labels(batch):
    imgs, labels = batch                     
    new_labels = torch.tensor([CLASS_TO_NEW_ID[label.item()]
                               for label in labels],
                               dtype=torch.long)
    return imgs, new_labels

# ---------- MODEL ----------
model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
for p in model.parameters():
    p.requires_grad = False      # freeze backbone
model.classifier[1] = nn.Linear(model.classifier[1].in_features, NUM_CLASSES)
for p in model.classifier.parameters():
    p.requires_grad = True
model = model.to(DEVICE)

criterion  = nn.CrossEntropyLoss()
optimizer  = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=1)

# ---------- METRIC STORAGE ----------
train_losses, val_losses = [], []
train_accs,  val_accs  = [], []

# ---------- HELPERS ----------
def epoch_metrics(loader):
    """Compute loss & accuracy (no gradient)."""
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    with torch.no_grad():
        for batch in loader:
            imgs, labels = remap_labels(batch)
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * imgs.size(0)
            correct    += (outputs.argmax(1) == labels).sum().item()
            n          += imgs.size(0)
    return total_loss / n, correct / n

def plot_curves():
    # Loss
    plt.figure()
    plt.plot(range(1, EPOCHS+1), train_losses, label='Train')
    plt.plot(range(1, EPOCHS+1), val_losses,   label='Validation')
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.title("Loss Convergence")
    plt.legend()
    plt.tight_layout()
    plt.savefig("./image_data/loss_curve.png")
    
    # Accuracy
    plt.figure()
    plt.plot(range(1, EPOCHS+1), train_accs, label='Train')
    plt.plot(range(1, EPOCHS+1), val_accs,   label='Validation')
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy Convergence")
    plt.legend()
    plt.tight_layout()
    plt.savefig("./image_data/accuracy_curve.png")

def evaluate(loader, name="Test"):
    model.eval()
    preds, labels_all = [], []
    with torch.no_grad():
        for batch in loader:
            imgs, labels = remap_labels(batch)
            imgs = imgs.to(DEVICE)
            outputs = model(imgs)
            preds.extend(outputs.argmax(1).cpu())
            labels_all.extend(labels)
    print(f"\n{name} Classification Report:")
    print(classification_report(labels_all, preds, target_names=TARGET_CLASSES))
    cm = confusion_matrix(labels_all, preds)

    plt.figure()
    plt.imshow(cm, cmap="Blues")
    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(f"./image_data/{name.lower()}_confusion_matrix.png")

def train():
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss, correct, n = 0.0, 0, 0
        for batch in train_loader:
            imgs, labels = remap_labels(batch)
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            correct      += (outputs.argmax(1) == labels).sum().item()
            n            += imgs.size(0)

        train_loss = running_loss / n
        train_acc  = correct / n
        val_loss, val_acc = epoch_metrics(val_loader)

        train_losses.append(train_loss);  val_losses.append(val_loss)
        train_accs .append(train_acc);    val_accs .append(val_acc)

        print(f"Epoch {epoch:2d}/{EPOCHS} "
              f"| Train Loss {train_loss:.4f}, Acc {train_acc:.3f} "
              f"| Val Loss {val_loss:.4f}, Acc {val_acc:.3f}")

        scheduler.step(val_loss)

    plot_curves()

# ---------- RUN ----------
if __name__ == "__main__":
    train()
    evaluate(val_loader,  "Validation")
    evaluate(test_loader, "Test")
