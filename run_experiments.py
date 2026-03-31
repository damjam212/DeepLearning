import argparse
import sys
import torch
import torch.nn as nn
import pandas as pd
import os
import numpy as np
from datetime import datetime
from src.dataset import get_dataloaders
from src.models import WideResNet, ConvNeXtModel, PrototypicalNet
from src.train import train_model, evaluate, set_seed

def get_args():
    parser = argparse.ArgumentParser(description="Deep Learning Project CINIC-10 - All Experiments")
    parser.add_argument('--data_dir', type=str, default='.', help="Path to CINIC-10 dataset directory")
    parser.add_argument('--epochs', type=int, default=20, help="Number of epochs per experiment (Baseline/Opt)")
    parser.add_argument('--aug_epochs', type=int, default=40, help="Number of epochs for augmentation experiments")
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    return parser.parse_args()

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
    
    if config['model'] == 'resnet':
        model = WideResNet(depth=16, widen_factor=4, num_classes=len(classes), dropout_rate=config.get('dropout', 0.3))
    elif config['model'] == 'convnext':
        model = ConvNeXtModel(num_classes=len(classes), drop_path_rate=config.get('stochastic_depth', 0.6))
    else:
        print(f"Skipping unknown model type: {config['model']}")
        return None
        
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
    history_file = os.path.join(exp_dir, f"history_{safe_name}_seed{seed}.csv")
    pd.DataFrame(history).to_csv(history_file, index=False)
    print(f">>> Training history saved to: {history_file}")
    
    print("\n>>> Final evaluation on TEST set...")
    criterion = nn.CrossEntropyLoss(label_smoothing=config.get('label_smoothing', 0.0))
    test_loss, test_acc, test_prec, test_rec, test_f1 = evaluate(model, test_loader, criterion, device=device)
    
    test_acc_str = f"{test_acc*100:.2f}%"
    print(f">>> TEST RESULT ({exp_name}): Acc: {test_acc_str} F1: {test_f1:.4f}\n")
    
    return {
        "Accuracy": test_acc_str, 
        "Raw_Acc": test_acc,
        "Test_F1": test_f1,
        "Test_Precision": test_prec,
        "Test_Recall": test_rec,
        "Test_Loss": test_loss,
        "Seed": seed
    }

def main():
    args = get_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = f"exp_{timestamp}"
    os.makedirs(exp_dir, exist_ok=True)
    
    summary_csv = os.path.join(exp_dir, f"summary_results.csv")
    results_list = []
    
    # Phase 1: Baseline and Hyperparameter Optimization
    initial_configs = {
        # "1. Baseline: WideResNet-16-4": {
        #     "model": "resnet", "lr": 1e-3, "batch_size": 32, "weight_decay": 0.05, 
        #     "aug_type": "none", "dropout": 0.3
        # },
        "1. Baseline: ConvNeXt": {
            "model": "convnext", "lr": 1e-3, "batch_size": 32, "weight_decay": 0.05, 
            "aug_type": "none", "stochastic_depth": 0.1
        },
        "2. Opt: Higher LR": {
            "model": "resnet", "lr": 3e-3, "batch_size": 32, "weight_decay": 0.05, 
            "aug_type": "none", "dropout": 0.3
        },
        "2. Opt: Stronger Weight Decay": {
            "model": "resnet", "lr": 1e-3, "batch_size": 32, "weight_decay": 0.1, 
            "aug_type": "none", "dropout": 0.4
        },
        "2. Opt: Smaller Batch Size (16)": {
            "model": "resnet", "lr": 1e-3, "batch_size": 16, "weight_decay": 0.05, 
            "aug_type": "none", "dropout": 0.3
        },
        "2. Opt: Higher Dropout (0.5)": {
            "model": "resnet", "lr": 1e-3, "batch_size": 32, "weight_decay": 0.05, 
            "aug_type": "none", "dropout": 0.5
        },
    }
    
    best_opt_config = None
    max_opt_acc = -1.0
    
    print("\n--- PHASE 1: OPTIMIZATION ---")
    for name, config in initial_configs.items():
        res = run_single_experiment(name, config, args.data_dir, args.epochs, args.device, exp_dir)
        if res:
            res.update({"Experiment": name})
            results_list.append(res)
            if res['Raw_Acc'] > max_opt_acc:
                max_opt_acc = res['Raw_Acc']
                best_opt_config = config.copy()
            pd.DataFrame(results_list).to_csv(summary_csv, index=False)

    # Phase 2: Augmentation with best config
    print("\n--- PHASE 2: AUGMENTATION ---")
    best_aug_config = None
    best_aug_name = ""
    max_aug_acc = -1.0
    
    if best_opt_config:
        aug_types = {"3. Augment: Standard": "standard", "3. Augment: Advanced": "advanced"}
        for name, aug_type in aug_types.items():
            config = best_opt_config.copy()
            config['aug_type'] = aug_type
            res = run_single_experiment(name, config, args.data_dir, args.aug_epochs, args.device, exp_dir)
            if res:
                res.update({"Experiment": name})
                results_list.append(res)
                if res['Raw_Acc'] > max_aug_acc:
                    max_aug_acc = res['Raw_Acc']
                    best_aug_config = config.copy()
                    best_aug_name = name
                pd.DataFrame(results_list).to_csv(summary_csv, index=False)

    # Phase 3: Final Robustness Check (3 Seeds for best overall model)
    print("\n--- PHASE 3: FINAL EVALUATION (3 SEEDS) ---")
    if best_aug_config:
        final_seeds = [43, 44] # 42 was already run in Phase 2
        seeds_results = []
        
        # Get the result from the original run (seed 42)
        original_res = next(r for r in results_list if r['Experiment'] == best_aug_name and r['Seed'] == 42)
        seeds_results.append(original_res)
        
        for seed in final_seeds:
            res = run_single_experiment(f"Final: Best Model Seed {seed}", best_aug_config, args.data_dir, args.aug_epochs, args.device, exp_dir, seed=seed)
            if res:
                res.update({"Experiment": f"Final: Best Model Seed {seed}"})
                results_list.append(res)
                seeds_results.append(res)
                pd.DataFrame(results_list).to_csv(summary_csv, index=False)
        
        # Calculate averages
        avg_acc = np.mean([r['Raw_Acc'] for r in seeds_results])
        avg_f1 = np.mean([r['Test_F1'] for r in seeds_results])
        std_acc = np.std([r['Raw_Acc'] for r in seeds_results])
        
        print("\n" + "#"*60)
        print(f" FINAL STATS FOR BEST MODEL: {best_aug_name}")
        print(f" Average Accuracy: {avg_acc*100:.2f}% (+/- {std_acc*100:.2f}%)")
        print(f" Average F1-Score: {avg_f1:.4f}")
        print("#"*60)

    print(f"\nSummary report saved to: {summary_csv}")

if __name__ == '__main__':
    main()
