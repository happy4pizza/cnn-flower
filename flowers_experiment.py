# flowers_experiment.py

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import numpy as np
from stopwatch import tic, toc, time_string
import flowers_module as flm

# ================
# Experiment Config
# ================

BATCH_SIZE = 32
NUM_CLASSES = 3
EPOCHS = 10
LEARNING_RATE = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TARGET_CLASSES = ['rose', 'petunia', 'watercress']

# ================
# Data Preparation
# ================

TARGET_INDICES = flm.get_target_indices(TARGET_CLASSES)
CLASS_TO_NEW_ID = flm.get_class_mapping(TARGET_INDICES)

train_set = flm.load_filtered_flowers("train", TARGET_INDICES, CLASS_TO_NEW_ID)
val_set   = flm.load_filtered_flowers("val", TARGET_INDICES, CLASS_TO_NEW_ID)
test_set  = flm.load_filtered_flowers("test", TARGET_INDICES, CLASS_TO_NEW_ID)

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_set, batch_size=BATCH_SIZE)
test_loader  = DataLoader(test_set, batch_size=BATCH_SIZE)

# ===========
# Model Setup
# ===========

model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(3 * 224 * 224, 512),
    nn.ReLU(),
    nn.Linear(512, 256),
    nn.ReLU(),
    nn.Linear(256, NUM_CLASSES)
).to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ===========
# Evaluation
# ===========

def model_eval(model, loader):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            outputs = model(X)
            preds = torch.argmax(outputs, dim=1)
            y_true.extend(y.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
    return np.array(y_true), np.array(y_pred)

# ===============
# Training Loop
# ===============

cost, train_acc_vec, dev_acc_vec = [], [], []
tic()
print("\nTraining model on Flowers102 subset...")

for epoch in range(EPOCHS):
    model.train()
    epoch_loss = 0.0
    for X, y in train_loader:
        X, y = X.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(X)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    
    cost.append(epoch_loss / len(train_loader))

    y_train_true, y_train_pred = model_eval(model, train_loader)
    y_dev_true, y_dev_pred = model_eval(model, val_loader)
    train_acc_vec.append(np.mean(y_train_true == y_train_pred))
    dev_acc_vec.append(np.mean(y_dev_true == y_dev_pred))

    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {cost[-1]:.4f} | Train Acc: {train_acc_vec[-1]:.4f} | Dev Acc: {dev_acc_vec[-1]:.4f}")

print(f"\nTraining completed in {time_string(toc())}")

# =====================
# Final Model Evaluation
# =====================

y_test_true, y_test_pred = model_eval(model, test_loader)
print("\nClassification Report:")
print(classification_report(y_test_true, y_test_pred, target_names=TARGET_CLASSES))
print("Confusion Matrix:")
print(confusion_matrix(y_test_true, y_test_pred))

# ===========
# Plotting
# ===========

epochs = np.arange(1, EPOCHS + 1)
plt.figure()
plt.plot(epochs, 100 * np.array(train_acc_vec), label='Train Accuracy')
plt.plot(epochs, 100 * np.array(dev_acc_vec), label='Dev Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.title('Model Accuracy Over Epochs')
plt.grid(True)
plt.legend()
plt.show()

plt.figure()
plt.plot(epochs, cost, label='Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss Over Epochs')
plt.grid(True)
plt.show()
