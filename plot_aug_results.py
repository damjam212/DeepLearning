import pandas as pd
import matplotlib.pyplot as plt
import os
import glob
import numpy as np

def plot_augmentation_analysis(exp_dir):
    if not os.path.exists(exp_dir):
        print(f"Error: Directory {exp_dir} not found.")
        return

    # 1. Setup output directory
    output_dir = os.path.join(exp_dir, "outputs")
    os.makedirs(output_dir, exist_ok=True)
    
    # 2. Find all history files
    history_files = glob.glob(os.path.join(exp_dir, "history_*.csv"))
    if not history_files:
        print("No history files found.")
        return

    # 3. Group files by experiment name (ignoring seed)
    # File format: history_{name}_seed{seed}.csv
    exp_groups = {}
    for f in history_files:
        basename = os.path.basename(f)
        # Extract name by removing 'history_' and '_seedXX.csv'
        parts = basename.split("_seed")
        exp_name = parts[0].replace("history_", "")
        if exp_name not in exp_groups:
            exp_groups[exp_name] = []
        exp_groups[exp_name].append(f)

    # 4. Generate comparison plots (Averages with Standard Deviation)
    plt.figure(figsize=(18, 8))
    ax1 = plt.subplot(1, 2, 1)
    ax2 = plt.subplot(1, 2, 2)
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    for i, (name, files) in enumerate(exp_groups.items()):
        all_acc = []
        all_loss = []
        
        for f in files:
            df = pd.read_csv(f)
            all_acc.append(df['val_acc'].values)
            all_loss.append(df['val_loss'].values)
            
            # Plot individual seeds as faint lines
            ax1.plot(df['epoch'], df['val_acc'], color=colors[i % len(colors)], alpha=0.15, linewidth=1)
            ax2.plot(df['epoch'], df['val_loss'], color=colors[i % len(colors)], alpha=0.15, linewidth=1)
        
        # Calculate mean and std
        epochs = range(1, len(all_acc[0]) + 1)
        mean_acc = np.mean(all_acc, axis=0)
        std_acc = np.std(all_acc, axis=0)
        mean_loss = np.mean(all_loss, axis=0)
        std_loss = np.std(all_loss, axis=0)
        
        label = name.replace("_", " ").title()
        
        # Plot Mean Accuracy
        ax1.plot(epochs, mean_acc, color=colors[i % len(colors)], label=f"{label} (mean)", linewidth=2.5)
        ax1.fill_between(epochs, mean_acc - std_acc, mean_acc + std_acc, color=colors[i % len(colors)], alpha=0.2)
        
        # Plot Mean Loss
        ax2.plot(epochs, mean_loss, color=colors[i % len(colors)], label=f"{label} (mean)", linewidth=2.5)
        ax2.fill_between(epochs, mean_loss - std_loss, mean_loss + std_loss, color=colors[i % len(colors)], alpha=0.2)

    # Styling
    ax1.set_title("Validation Accuracy Comparison (3 Seeds Mean)", fontsize=14, fontweight='bold')
    ax1.set_xlabel("Epoch", fontsize=12); ax1.set_ylabel("Accuracy", fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.6); ax1.legend()
    ax1.set_ylim([0, 1.0])

    ax2.set_title("Validation Loss Comparison (3 Seeds Mean)", fontsize=14, fontweight='bold')
    ax2.set_xlabel("Epoch", fontsize=12); ax2.set_ylabel("Loss", fontsize=12)
    ax2.grid(True, linestyle='--', alpha=0.6); ax2.legend()

    plt.tight_layout()
    comparison_plot = os.path.join(output_dir, "augmentation_comparison_summary.png")
    plt.savefig(comparison_plot, dpi=150)
    print(f"\n>>> Comparison plot saved to: {comparison_plot}")

    # 5. Generate individual reports for each specific run
    print("\nGenerating individual seed reports...")
    for f in history_files:
        df = pd.read_csv(f)
        name = os.path.basename(f).replace(".csv", "").replace("history_", "")
        
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6))
        a1.plot(df['epoch'], df['train_acc'], '--', label='Train Acc', alpha=0.6)
        a1.plot(df['epoch'], df['val_acc'], '-', label='Val Acc', linewidth=2)
        a1.set_title(f"Accuracy: {name}")
        a1.legend(); a1.grid(True, alpha=0.3)
        
        a2.plot(df['epoch'], df['train_loss'], '--', label='Train Loss', alpha=0.6)
        a2.plot(df['epoch'], df['val_loss'], '-', label='Val Loss', linewidth=2)
        a2.set_title(f"Loss: {name}")
        a2.legend(); a2.grid(True, alpha=0.3)
        
        plt.savefig(os.path.join(output_dir, f"run_{name}.png"), dpi=100)
        plt.close()

    print(f">>> All plots generated in: {output_dir}")

if __name__ == "__main__":
    # Specific directory requested by the user
    target_folder = r"C:\Users\damja\Desktop\DeepLearning\exp_aug_only_20260331_000919"
    plot_augmentation_analysis(target_folder)
