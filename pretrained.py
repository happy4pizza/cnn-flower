"""
Fine-tune EfficientNet-B0 on three classes from Flowers-102
and plot convergence curves + confusion matrices.

Run with:  python main.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from torchvision.datasets import Flowers102
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt

# ---------- PARAMETERS ----------
BATCH_SIZE     = 32
NUM_CLASSES    = 3
EPOCHS         = 25
LEARNING_RATE  = 1e-3
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------- CLASS SELECTION ----------
ALL_FLOWER_CLASSES = [
    'alpine sea holly', 'anthurium', 'artichoke', 'azalea', 'ball moss', 'balloon flower',
    'barbeton daisy', 'bearded iris', 'bee balm', 'bird of paradise', 'bishop of llandaff',
    'black-eyed susan', 'blackberry lily', 'blanket flower', 'bolero deep blue', 'bougainvillea',
    'bromelia', 'buttercup', 'californian poppy', 'camellia', 'canna lily', 'canterbury bells',
    'cape flower', 'carnation', 'cautleya spicata', 'clematis', "colt's foot", 'columbine',
    'common dandelion', 'corn poppy', 'cyclamen', 'daffodil', 'desert-rose', 'english marigold',
    'fritillary', 'garden phlox', 'gaura', 'gazania', 'geranium', 'giant white arum lily',
    'globe thistle', 'globe-flower', 'grape hyacinth', 'great masterwort', 'hard-leaved pocket orchid',
    'hibiscus', 'hippeastrum', 'iris', 'japanese anemone', 'king protea', 'lenten rose',
    'lotus', 'love in the mist', 'magnolia', 'mallow', 'marigold', 'mexican aster',
    'mexican petunia', 'monkshood', 'moon orchid', 'morning glory', 'orange dahlia',
    'osteospermum', 'oxeye daisy', 'passion flower', 'pelargonium', 'peruvian lily', 'petunia',
    'pincushion flower', 'pink primrose', 'pink-yellow dahlia?', 'poinsettia', 'primula',
    'prince of wales feathers', 'purple coneflower', 'red ginger', 'rose', 'ruby-lipped cattleya',
    'siam tulip', 'snapdragon', 'spear thistle', 'spring crocus', 'stemless gentian', 'sunflower',
    'sweet pea', 'sweet william', 'sword lily', 'thorn apple', 'tiger lily', 'toad lily',
    'tree mallow', 'tree poppy', 'trumpet creeper', 'wallflower', 'water lily', 'watercress',
    'wild pansy', 'windflower', 'yellow iris'
]
TARGET_CLASSES  = ['rose', 'petunia', 'watercress']
TARGET_INDICES  = [ALL_FLOWER_CLASSES.index(name) for name in TARGET_CLASSES]
CLASS_TO_NEW_ID = {idx: new for new, idx in enumerate(TARGET_INDICES)}

# ---------- TRANSFORMS ----------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ---------- DATA ----------
def filter_flowers102(split: str):
    dataset = Flowers102(root="./data", split=split, transform=transform, download=True)
    keep = [i for i, lab in enumerate(dataset._labels) if (lab - 1) in TARGET_INDICES]
    return Subset(dataset, keep)

train_set = filter_flowers102("train")
val_set   = filter_flowers102("val")
test_set  = filter_flowers102("test")

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE)
test_loader  = DataLoader(test_set,  batch_size=BATCH_SIZE)

def remap_labels(batch):
    imgs, labels = batch
    # labels are still 1-indexed
    new_labels = torch.tensor([CLASS_TO_NEW_ID[label.item() - 1] for label in labels])
    return imgs, new_labels

# ---------- MODEL ----------
model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
for p in model.parameters():
    p.requires_grad = False      # freeze backbone
model.classifier[1] = nn.Linear(model.classifier[1].in_features, NUM_CLASSES)
for p in model.classifier.parameters():      # fine-tune head
    p.requires_grad = True
model = model.to(DEVICE)

criterion  = nn.CrossEntropyLoss()
optimizer  = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler  = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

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
    plt.savefig("loss_curve.png")
    # Accuracy
    plt.figure()
    plt.plot(range(1, EPOCHS+1), train_accs, label='Train')
    plt.plot(range(1, EPOCHS+1), val_accs,   label='Validation')
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy Convergence")
    plt.legend()
    plt.tight_layout()
    plt.savefig("accuracy_curve.png")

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
    plt.savefig(f"{name.lower()}_confusion_matrix.png")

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

        scheduler.step()

    plot_curves()

# ---------- RUN ----------
if __name__ == "__main__":
    train()
    evaluate(val_loader,  "Validation")
    evaluate(test_loader, "Test")
