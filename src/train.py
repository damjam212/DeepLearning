import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import time
from tqdm import tqdm
import random
import numpy as np
from sklearn.metrics import precision_recall_fscore_support

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f">>> Ustawiono ziarno deterministyczne: {seed}")

def get_metrics(all_labels, all_preds):
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='macro', zero_division=0)
    return precision, recall, f1

def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params

def train_model(model, train_loader, valid_loader, epochs=1, lr=1e-3, weight_decay=1e-2, label_smoothing=0.0, warmup_epochs=0, device='cpu'):
    model = model.to(device)
    
    total, trainable = count_parameters(model)
    print(f"Liczba parametrów modelu: {total:,}")
    print(f"Liczba trenowalnych parametrów: {trainable:,}")
    print("-" * 30)

    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    # Scheduler for the main training phase (after warmup)
    main_epochs = epochs - warmup_epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=main_epochs) if main_epochs > 0 else None
    
    best_acc = 0.0
    history = []
    
    for epoch in range(epochs):
        epoch_metrics = {"epoch": epoch + 1}
        print(f"Epoch {epoch+1}/{epochs}")
        
        # Linear Warmup
        if epoch < warmup_epochs:
            warmup_lr = (epoch + 1) / warmup_epochs * lr
            for param_group in optimizer.param_groups:
                param_group['lr'] = warmup_lr
            print(f"Warmup LR: {warmup_lr:.6f}")
        
        current_lr = optimizer.param_groups[0]['lr']
        epoch_metrics["lr"] = current_lr
            
        model.train()
        running_loss = 0.0
        all_labels = []
        all_preds = []
        
        loop = tqdm(train_loader, leave=False)
        for inputs, labels in loop:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
            
            loop.set_description(f"Train - Loss: {loss.item():.4f}")
            
        epoch_loss = running_loss / len(all_labels)
        train_acc = (np.array(all_labels) == np.array(all_preds)).mean()
        train_prec, train_rec, train_f1 = get_metrics(all_labels, all_preds)
        
        print(f"Train Loss: {epoch_loss:.4f} Acc: {train_acc*100:.2f}% F1: {train_f1:.4f}")
        
        epoch_metrics.update({
            "train_loss": epoch_loss,
            "train_acc": train_acc,
            "train_precision": train_prec,
            "train_recall": train_rec,
            "train_f1": train_f1
        })
        
        # Validation
        val_loss, val_acc, val_prec, val_rec, val_f1 = evaluate(model, valid_loader, criterion, device=device)
        print(f"Val Loss: {val_loss:.4f} Acc: {val_acc*100:.2f}% F1: {val_f1:.4f}")
        
        epoch_metrics.update({
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_precision": val_prec,
            "val_recall": val_rec,
            "val_f1": val_f1
        })
        
        history.append(epoch_metrics)
        
        # Step scheduler only after warmup
        if scheduler and epoch >= warmup_epochs:
            scheduler.step()
            
    return model, history

def evaluate(model, loader, criterion, device='cpu'):
    model.eval()
    running_loss = 0.0
    all_labels = []
    all_preds = []
    
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
            
    val_loss = running_loss / len(all_labels)
    val_acc = (np.array(all_labels) == np.array(all_preds)).mean()
    val_prec, val_rec, val_f1 = get_metrics(all_labels, all_preds)
    
    return val_loss, val_acc, val_prec, val_rec, val_f1

if __name__ == "__main__":
    print("Testing train script logic locally...")
