import argparse
import sys
import torch
import torch.nn as nn
import pandas as pd
import os
from datetime import datetime
from src.dataset import get_dataloaders
from src.models import ResNetBaseline, ConvNeXtModel, PrototypicalNet
from src.train import train_model, evaluate

def get_args():
    parser = argparse.ArgumentParser(description="Deep Learning Project CINIC-10 - All Experiments")
    parser.add_argument('--data_dir', type=str, default='.', help="Path to CINIC-10 dataset directory")
    parser.add_argument('--epochs', type=int, default=15, help="Number of epochs per experiment")
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    return parser.parse_args()

def run_single_experiment(exp_name, config, data_dir, epochs, device):
    print(f"\n{'='*60}")
    print(f" EKSPERYMENT: {exp_name}")
    print(f" KONFIGURACJA: {config}")
    print(f"{'='*60}")

    train_loader, valid_loader, test_loader, classes = get_dataloaders(
        data_dir=data_dir, 
        batch_size=config['batch_size'], 
        augmentation_type=config['aug_type']
    )
    
    if config['model'] == 'resnet':
        model = ResNetBaseline(num_classes=len(classes), dropout=config.get('dropout', 0.4))
    elif config['model'] == 'convnext':
        model = ConvNeXtModel(num_classes=len(classes), drop_path_rate=config.get('stochastic_depth', 0.6))
    else:
        print(f"Skipping unknown model type: {config['model']}")
        return {"Accuracy": "0.00%"}
        
    model = train_model(
        model, 
        train_loader, 
        valid_loader, 
        epochs=epochs, 
        lr=config['lr'], 
        weight_decay=config['weight_decay'], 
        label_smoothing=config.get('label_smoothing', 0.0),
        warmup_epochs=config.get('warmup_epochs', 0),
        device=device
    )
    
    print("\n>>> Ewaluacja końcowa na zbiorze TESTOWYM...")
    criterion = nn.CrossEntropyLoss(label_smoothing=config.get('label_smoothing', 0.0))
    _, test_acc = evaluate(model, test_loader, criterion, device=device)
    
    test_acc_str = f"{test_acc*100:.2f}%"
    print(f">>> WYNIK TESTOWY ({exp_name}): {test_acc_str}\n")
    
    return {"Accuracy": test_acc_str, "Raw_Acc": test_acc}

def main():
    args = get_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_csv = f"results_{timestamp}.csv"
    
    # Etap 1: Baseline i Optymalizacja
    initial_experiments = {
        "1. Baseline: ResNet": {
            "model": "resnet", "lr": 2e-3, "batch_size": 64, "weight_decay": 0.1, 
            "aug_type": "none", "dropout": 0.4
        },
        "1. Baseline: ConvNeXt": {
            "model": "convnext", "lr": 4e-3, "batch_size": 128, "weight_decay": 0.05, 
            "aug_type": "none", "stochastic_depth": 0.1, "label_smoothing": 0.1, "warmup_epochs": 5
        },
        "2. Optymalizacja: Nizszy LR": {
            "model": "convnext", "lr": 1e-3, "batch_size": 128, "weight_decay": 0.05, 
            "aug_type": "none", "stochastic_depth": 0.1, "label_smoothing": 0.1, "warmup_epochs": 5
        },
        "2. Regularyzacja: Wiekszy DropPath": {
            "model": "convnext", "lr": 1e-3, "batch_size": 128, "weight_decay": 0.1, 
            "aug_type": "none", "stochastic_depth": 0.3, "label_smoothing": 0.1, "warmup_epochs": 5
        },
    }
    
    results_list = []
    best_config = None
    max_acc = -1.0
    
    try:
        # Uruchomienie pierwszej fazy
        for exp_name, config in initial_experiments.items():
            res = run_single_experiment(exp_name, config, args.data_dir, args.epochs, args.device)
            
            row = {"Experiment": exp_name, "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
            row.update(config)
            row.update(res)
            results_list.append(row)
            
            # Aktualizacja najlepszej konfiguracji do augmentacji
            if res['Raw_Acc'] > max_acc:
                max_acc = res['Raw_Acc']
                best_config = config.copy()
            
            pd.DataFrame(results_list).to_csv(output_csv, index=False)

        # Etap 2: Augmentacja dla najlepszego modelu
        if best_config:
            print(f"\n{'*'*60}")
            print(f" WYBRANO NAJLEPSZĄ KONFIGURACJĘ DO AUGMENTACJI: {best_config['model']}")
            print(f"{'*'*60}\n")
            
            aug_experiments = {
                "3. Augmentacja: Standardowa": "standard",
                "3. Augmentacja: AutoAugment": "advanced"
            }
            
            for exp_name, aug_type in aug_experiments.items():
                config = best_config.copy()
                config['aug_type'] = aug_type
                
                # Dla augmentacji ustawiamy na sztywno 20 epok
                res = run_single_experiment(exp_name, config, args.data_dir, 20, args.device)
                
                row = {"Experiment": exp_name, "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
                row.update(config)
                row.update(res)
                results_list.append(row)
                pd.DataFrame(results_list).to_csv(output_csv, index=False)

    except Exception as e:
        print(f"\nBłąd krytyczny: {e}")
        import traceback
        traceback.print_exc()
        
    print("\n" + "="*90)
    print(f"{'FINALNE PODSUMOWANIE EKSPERYMENTÓW':^90}")
    print("="*90)
    if results_list:
        df = pd.DataFrame(results_list)
        print(df[['Experiment', 'model', 'lr', 'weight_decay', 'aug_type', 'Accuracy']].to_string(index=False))
    print("="*90)
    print(f"Kompletny raport CSV: {output_csv}")

if __name__ == '__main__':
    main()
