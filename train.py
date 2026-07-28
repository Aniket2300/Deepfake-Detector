import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from tqdm import tqdm


def train_one_epoch(model, loader, optimizer, criterion, device, epoch_num, total_epochs):
    model.train()
    total_loss, correct = 0, 0
    progress = tqdm(loader, desc=f"Epoch {epoch_num}/{total_epochs} [train]", leave=False)
    for images, labels in progress:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        batch_correct = (outputs.argmax(1) == labels).sum().item()
        correct += batch_correct

        progress.set_postfix(loss=f"{loss.item():.3f}", acc=f"{batch_correct/images.size(0):.3f}")

    return total_loss / len(loader.dataset), correct / len(loader.dataset)


def evaluate(model, loader, criterion, device, desc="valid"):
    model.eval()
    total_loss, correct = 0, 0
    progress = tqdm(loader, desc=f"  [{desc}]", leave=False)
    with torch.no_grad():
        for images, labels in progress:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
    return total_loss / len(loader.dataset), correct / len(loader.dataset)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    BATCH_SIZE = 64
    NUM_WORKERS = 6
    PIN_MEMORY = True
    PERSISTENT_WORKERS = True

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dir = "data/real_vs_fake_cropped/real-vs-fake/train"
    valid_dir = "data/real_vs_fake_cropped/real-vs-fake/valid"
    test_dir  = "data/real_vs_fake_cropped/real-vs-fake/test"

    train_data = datasets.ImageFolder(train_dir, transform=transform)
    valid_data = datasets.ImageFolder(valid_dir, transform=transform)
    test_data  = datasets.ImageFolder(test_dir, transform=transform)

    print("Classes:", train_data.classes)

    loader_kwargs = dict(
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        persistent_workers=PERSISTENT_WORKERS if NUM_WORKERS > 0 else False,
    )
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, **loader_kwargs)
    valid_loader = DataLoader(valid_data, batch_size=BATCH_SIZE, shuffle=False, **loader_kwargs)
    test_loader  = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False, **loader_kwargs)

    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    # --- Freezing strategy ---
    # Freeze everything first...
    for param in model.parameters():
        param.requires_grad = False
    # ...then unfreeze layer4 (the last conv block). This is the block whose feature
    # maps Grad-CAM reads from, and it's the part of the backbone most responsible for
    # high-level, task-specific patterns (vs layer1/layer2, which mostly detect generic
    # edges/textures that are already fine as-is from ImageNet). Letting layer4 adapt
    # gives the model room to learn face-forgery-specific cues instead of just re-using
    # generic ImageNet object features, which should sharpen where Grad-CAM lights up.
    for param in model.layer4.parameters():
        param.requires_grad = True

    model.fc = nn.Sequential(
        nn.Linear(model.fc.in_features, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, 2)
    )
    # fc is newly created, so it's trainable by default (requires_grad=True already)
    model = model.to(device)

    # label_smoothing softens the training targets: instead of telling the model
    # "be 100% certain this is class fake" (a one-hot target), it trains toward
    # something like "be ~90% certain, leave ~10% spread across the wrong class."
    # Without this, cross-entropy loss keeps rewarding the model for pushing
    # probabilities closer and closer to 0 or 1 forever, which is exactly what
    # produced the block of 100.0% confidences you saw in Grad-CAM. This caps
    # that incentive, so predicted probabilities stay closer to how often the
    # model is actually right (calibration), instead of always maxing out.
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Differential learning rates: layer4 is pretrained and already "knows" useful
    # features, so it only needs small nudges (lower LR) to specialize. fc is brand
    # new / randomly initialized, so it needs a normal-sized LR to learn from scratch.
    optimizer = optim.Adam([
        {"params": model.layer4.parameters(), "lr": 1e-4},
        {"params": model.fc.parameters(), "lr": 1e-3},
    ])

    EPOCHS = 5
    print(f"\nStarting training for {EPOCHS} epochs (fine-tuning layer4 + fc)...\n")

    for epoch in range(EPOCHS):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device, epoch + 1, EPOCHS)
        val_loss, val_acc = evaluate(model, valid_loader, criterion, device, desc="valid")
        print(f"Epoch {epoch+1}/{EPOCHS} | Train loss: {train_loss:.3f} acc: {train_acc:.3f} | Val loss: {val_loss:.3f} acc: {val_acc:.3f}")

    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/deepfake_resnet18.pt")
    print("\nModel saved to models/deepfake_resnet18.pt")

    print("\nEvaluating on test set...\n")
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="  [test]"):
            images = images.to(device, non_blocking=True)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)[:, 1]
            preds = outputs.argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    print()
    print(classification_report(all_labels, all_preds, target_names=train_data.classes))
    print("Confusion matrix:\n", confusion_matrix(all_labels, all_preds))
    print("ROC-AUC:", roc_auc_score(all_labels, all_probs))


if __name__ == "__main__":
    main()