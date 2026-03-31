import pandas as pd
import matplotlib.pyplot as plt
import os
import glob
import numpy as np

def plot_individual_experiments(exp_dir):
    if not os.path.exists(exp_dir):
        print(f"Error: Directory {exp_dir} not found.")
        return

    # 1. Create 'outputs' folder inside the experiment directory
    output_dir = os.path.join(exp_dir, "outputs")
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n>>> Results will be saved to: {output_dir}")

    # 2. Load summary results to see what experiments we have
    summary_path = os.path.join(exp_dir, "summary_results.csv")
    if os.path.exists(summary_path):
        summary_df = pd.read_csv(summary_path)
        print("Summary of experiments found:")
        print(summary_df[['Experiment', 'Accuracy', 'Test_F1']])
        print("-" * 50)

    # 3. Find all history files
    history_files = glob.glob(os.path.join(exp_dir, "history_*.csv"))
    if not history_files:
        print("No history files found in the directory.")
        return

    # 4. Generate individual plots for each experiment
    for file_path in history_files:
        df = pd.read_csv(file_path)
        raw_name = os.path.basename(file_path).replace("history_", "").replace(".csv", "")
        pretty_name = raw_name.replace("_", " ").title()
        
        # Create a single figure with 2 subplots (Acc and Loss)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Plot Accuracy
        ax1.plot(df['epoch'], df['train_acc'], 'o--', label='Train Accuracy', color='blue', alpha=0.7)
        ax1.plot(df['epoch'], df['val_acc'], 's-', label='Val Accuracy', color='darkblue', linewidth=2)
        ax1.set_title(f'Accuracy: {pretty_name}', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Accuracy', fontsize=12)
        ax1.grid(True, linestyle='--', alpha=0.5)
        ax1.legend()
        ax1.set_ylim([0, 1.05])

        # Plot Loss
        ax2.plot(df['epoch'], df['train_loss'], 'o--', label='Train Loss', color='red', alpha=0.7)
        ax2.plot(df['epoch'], df['val_loss'], 's-', label='Val Loss', color='darkred', linewidth=2)
        ax2.set_title(f'Loss: {pretty_name}', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Loss', fontsize=12)
        ax2.grid(True, linestyle='--', alpha=0.5)
        ax2.legend()

        plt.suptitle(f"Training Progress - {pretty_name}", fontsize=16, y=1.02)
        plt.tight_layout()
        
        # Save individual plot
        output_file = os.path.join(output_dir, f"plot_{raw_name}.png")
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        plt.close() # Close to save memory
        print(f"Generated plot: {output_file}")

    print(f"\n>>> All individual plots saved successfully in {output_dir}")

if __name__ == "__main__":
    # Path provided by the user
    target_dir = r"C:\Users\damja\Desktop\DeepLearning\exp_20260330_161005"
    plot_individual_experiments(target_dir)
