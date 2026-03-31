import torch
import torch.nn as nn
import pandas as pd
import os
import numpy as np
from datetime import datetime
from src.dataset import get_dataloaders
from src.models import WideResNet
from src.train import train_model, evaluate, set_seed

def run_single_experiment(exp_name, config, data_dir, epochs, device, exp_dir, seed=42):
    set_seed(seed)
    print(f"\n{'='*60}")
    print(f" EXPERIMENT: {exp_name} (Seed: {seed})")
    print(f" CONFIGURATION: {config}")
    print(f"{'='*60}")

    train_loader, valid_loader, test_loader, classes = get_dataloaders(
        data_dir=data_dir, 
        batch_size=config['batch_size'], 
        augmentation_type=config['aug_type']
    )
    
    # Using WideResNet-16-4 for better generalization on small data
    model = WideResNet(
        depth=16, 
        widen_factor=4, 
        num_classes=len(classes), 
        dropout_rate=config.get('dropout', 0.3)
    )
        
    model, history = train_model(
        model, 
        train_loader, 
        valid_loader, 
        epochs=epochs, 
        lr=config['lr'], 
        weight_decay=config['weight_decay'], 
        label_smoothing=0.0,
        warmup_epochs=0,
        device=device
    )

    # Save per-epoch metrics
    safe_name = exp_name.replace(" ", "_").replace(".", "").replace(":", "").lower()
    history_file = os.path.join(exp_dir, f"history_{safe_name}_seed{seed}.csv")
    pd.DataFrame(history).to_csv(history_file, index=False)
    print(f">>> Training history saved to: {history_file}")
    
    print("\n>>> Final evaluation on TEST set...")
    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc, test_prec, test_rec, test_f1 = evaluate(model, test_loader, criterion, device=device)
    
    test_acc_str = f"{test_acc*100:.2f}%"
    print(f">>> TEST RESULT ({exp_name}): Acc: {test_acc_str} F1: {test_f1:.4f}\n")
    
    return {
        "Experiment": exp_name,
        "Accuracy": test_acc_str, 
        "Raw_Acc": test_acc,
        "Test_F1": test_f1,
        "Seed": seed,
        "Augmentation": config['aug_type']
    }

def main():
    data_dir = '.'
    epochs = 60
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = f"exp_aug_only_{timestamp}"
    os.makedirs(exp_dir, exist_ok=True)
    
    summary_csv = os.path.join(exp_dir, f"augmentation_results.csv")
    results_list = []
    
    # Best established configuration for WideResNet
    base_config = {
        "model": "wideresnet", 
        "lr": 5e-4, 
        "batch_size": 32, 
        "weight_decay": 0.05, 
        "dropout": 0.3
    }
    
    aug_experiments = {
        "3. Augment: Standard": "standard",
        "3. Augment: Advanced": "advanced"
    }
    
    seeds = [42, 43, 44]
    
    print(f"\n--- RUNNING AUGMENTATION EXPERIMENTS (WRN-16-4, {epochs} EPOCHS, 3 SEEDS) ---")
    
    for name, aug_type in aug_experiments.items():
        config = base_config.copy()
        config['aug_type'] = aug_type
        
        for seed in seeds:
            res = run_single_experiment(name, config, data_dir, epochs, device, exp_dir, seed=seed)
            if res:
                results_list.append(res)
                pd.DataFrame(results_list).to_csv(summary_csv, index=False)

    # Calculate and display averages
    print("\n" + "="*80)
    print(f"{'FINAL AUGMENTATION SUMMARY (AVERAGED OVER 3 SEEDS)':^80}")
    print("="*80)
    
    df = pd.DataFrame(results_list)
    summary_stats = df.groupby('Augmentation').agg({
        'Raw_Acc': ['mean', 'std'],
        'Test_F1': ['mean', 'std']
    })
    
    print(summary_stats)
    print("="*80)
    print(f"Summary report saved to: {summary_csv}")

if __name__ == '__main__':
    main()
