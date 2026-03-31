import torch
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import os
import numpy as np

# Import GaussianNoise from your project
from src.dataset import GaussianNoise

def visualize_all_augs(image_path, num_samples=3):
    if not os.path.exists(image_path):
        print(f"Error: Image {image_path} not found.")
        return

    # 1. Load the original image
    img = Image.open(image_path).convert('RGB')
    
    # 2. Define your "Standard" augmentation pipeline (from src/dataset.py)
    # We use larger resize for visualization clarity
    standard_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomGrayscale(p=0.2), # Increased for visualization
        transforms.ToTensor(),
        GaussianNoise(0., 0.05),
        transforms.ToPILImage() # Convert back to PIL for plotting
    ])

    # 3. Define your "Advanced" augmentation pipeline (AutoAugment)
    advanced_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.AutoAugment(policy=transforms.AutoAugmentPolicy.CIFAR10)
    ])

    # 4. Create a plot (3 rows: Original, Standard, Advanced)
    fig, axes = plt.subplots(3, num_samples + 1, figsize=(15, 10))
    
    # Row 0: Original
    axes[0, 0].imshow(img.resize((128, 128)))
    axes[0, 0].set_ylabel("Original", fontsize=12, fontweight='bold')
    for j in range(num_samples + 1):
        if j > 0: axes[0, j].axis('off')
        axes[0, j].set_xticks([]); axes[0, j].set_yticks([])
    axes[0, 0].set_title("Base Image (128x128)")

    # Row 1: Standard Augmentation Samples
    axes[1, 0].set_ylabel("Standard", fontsize=12, fontweight='bold')
    print("Generating Standard augmentation samples...")
    for i in range(num_samples + 1):
        aug_img = standard_transform(img)
        axes[1, i].imshow(aug_img)
        axes[1, i].set_xticks([]); axes[1, i].set_yticks([])
        if i > 0: axes[1, i].set_title(f"Sample {i}")

    # Row 2: Advanced Augmentation Samples
    axes[2, 0].set_ylabel("Advanced", fontsize=12, fontweight='bold')
    print("Generating Advanced (AutoAugment) samples...")
    for i in range(num_samples + 1):
        aug_img = advanced_transform(img)
        axes[2, i].imshow(aug_img)
        axes[2, i].set_xticks([]); axes[2, i].set_yticks([])
        if i > 0: axes[2, i].set_title(f"Sample {i}")

    plt.tight_layout()
    output_path = "all_augmentations_comparison.png"
    plt.savefig(output_path, dpi=150)
    print(f"\n>>> Comparison visualization saved as: {output_path}")
    print(">>> This image shows how both 'Standard' and 'Advanced' pipelines transform your data.")

if __name__ == "__main__":
    # Path found in your directory
    sample_img = r"C:\Users\damja\Desktop\DeepLearning\test\airplane\cifar10-test-10.png"
    visualize_all_augs(sample_img)
