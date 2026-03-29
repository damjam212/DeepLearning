import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import time
from tqdm import tqdm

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
    
    for epoch in range(epochs):
        print(f"Epoch {epoch+1}/{epochs}")
        
        # Linear Warmup
        if epoch < warmup_epochs:
            warmup_lr = (epoch + 1) / warmup_epochs * lr
            for param_group in optimizer.param_groups:
                param_group['lr'] = warmup_lr
            print(f"Warmup LR: {warmup_lr:.6f}")
            
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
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
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            loop.set_description(f"Train - Loss: {loss.item():.4f}")
            
        epoch_loss = running_loss / total
        epoch_acc = correct / total
        print(f"Train Loss: {epoch_loss:.4f} Acc: {epoch_acc*100:.2f}%")
        
        # Validation
        val_loss, val_acc = evaluate(model, valid_loader, criterion, device=device)
        print(f"Val Loss: {val_loss:.4f} Acc: {val_acc*100:.2f}%")
        
        # Step scheduler only after warmup
        if scheduler and epoch >= warmup_epochs:
            scheduler.step()
        elif not scheduler and epoch >= warmup_epochs:
            pass # No scheduler defined
            
    return model

def evaluate(model, loader, criterion, device='cpu'):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
    val_loss = running_loss / total
    val_acc = correct / total
    return val_loss, val_acc

if __name__ == "__main__":
    print("Testing train script logic locally...")
    # Add dummy test code here if required
