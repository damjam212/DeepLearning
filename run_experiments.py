import argparse
import sys
import torch
import torch.nn as nn
import pandas as pd
import os
from datetime import datetime
from src.dataset import get_dataloaders
from src.models import WideResNet, ConvNeXtModel, PrototypicalNet
from src.train import train_model, evaluate, set_seed

def get_args():
    parser = argparse.ArgumentParser(description="Deep Learning Project CINIC-10 - All Experiments")
    parser.add_argument('--data_dir', type=str, default='.', help="Path to CINIC-10 dataset directory")
    parser.add_argument('--epochs', type=int, default=20, help="Number of epochs per experiment")
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    return parser.parse_args()

def run_single_experiment(exp_name, config, data_dir, epochs, device, exp_dir):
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
        # Używamy mniejszego WRN-16-4 (depth=16, widen_factor=4) dla mniejszego zbioru danych
        model = WideResNet(depth=16, widen_factor=4, num_classes=len(classes), dropout_rate=config.get('dropout', 0.3))
    elif config['model'] == 'convnext':
        model = ConvNeXtModel(num_classes=len(classes), drop_path_rate=config.get('stochastic_depth', 0.6))
    else:
        print(f"Skipping unknown model type: {config['model']}")
        return {"Accuracy": "0.00%"}
        
    model, history = train_model(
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

    # Save per-epoch metrics
    safe_name = exp_name.replace(" ", "_").replace(".", "").replace(":", "").lower()
    history_file = os.path.join(exp_dir, f"history_{safe_name}.csv")
    pd.DataFrame(history).to_csv(history_file, index=False)
    print(f">>> Zapisano historię treningu do: {history_file}")
    
    print("\n>>> Ewaluacja końcowa na zbiorze TESTOWYM...")
    criterion = nn.CrossEntropyLoss(label_smoothing=config.get('label_smoothing', 0.0))
    test_loss, test_acc, test_prec, test_rec, test_f1 = evaluate(model, test_loader, criterion, device=device)
    
    test_acc_str = f"{test_acc*100:.2f}%"
    print(f">>> WYNIK TESTOWY ({exp_name}): Acc: {test_acc_str} F1: {test_f1:.4f}\n")
    
    return {
        "Accuracy": test_acc_str, 
        "Raw_Acc": test_acc,
        "Test_F1": test_f1,
        "Test_Precision": test_prec,
        "Test_Recall": test_rec,
        "Test_Loss": test_loss
    }

def main():
    args = get_args()
    set_seed(42)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = f"exp_{timestamp}"
    os.makedirs(exp_dir, exist_ok=True)
    
    output_csv = os.path.join(exp_dir, f"summary_results.csv")
    
    # Etap 1: Baseline i Optymalizacja WideResNet
    initial_experiments = {
        "1. Baseline: WideResNet-16-4": {
            "model": "resnet", "lr": 1e-3, "batch_size": 32, "weight_decay": 0.05, 
            "aug_type": "none", "dropout": 0.3
        },
        "2. Optymalizacja: Wyzszy LR": {
            "model": "resnet", "lr": 3e-3, "batch_size": 32, "weight_decay": 0.05, 
            "aug_type": "none", "dropout": 0.3
        },
        "2. Optymalizacja: Silniejszy Weight Decay": {
            "model": "resnet", "lr": 1e-3, "batch_size": 32, "weight_decay": 0.1, 
            "aug_type": "none", "dropout": 0.4
        },
        "2. Optymalizacja: Mniejszy Batch Size (16)": {
            "model": "resnet", "lr": 1e-3, "batch_size": 16, "weight_decay": 0.05, 
            "aug_type": "none", "dropout": 0.3
        },
        "2. Optymalizacja: Wiekszy Dropout (0.5)": {
            "model": "resnet", "lr": 1e-3, "batch_size": 32, "weight_decay": 0.05, 
            "aug_type": "none", "dropout": 0.5
        },
    }
    
    results_list = []
    best_config = None
    max_acc = -1.0
    
    try:
        # Uruchomienie pierwszej fazy
        for exp_name, config in initial_experiments.items():
            res = run_single_experiment(exp_name, config, args.data_dir, args.epochs, args.device, exp_dir)
            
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
                
                # Dla augmentacji ustawiamy na sztywno 40 epok
                res = run_single_experiment(exp_name, config, args.data_dir, 40, args.device, exp_dir)
                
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
