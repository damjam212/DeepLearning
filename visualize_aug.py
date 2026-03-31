import torch
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import os

def visualize_augmentations(image_path, num_samples=5):
    if not os.path.exists(image_path):
        print(f"Error: Image {image_path} not found.")
        return

    # 1. Load the original image
    img = Image.open(image_path).convert('RGB')
    
    # 2. Define the 'advanced' augmentation used in your project
    # We resize it larger (128x128) just for visualization clarity
    viz_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.AutoAugment(policy=transforms.AutoAugmentPolicy.CIFAR10)
    ])

    # 3. Create a plot
    plt.figure(figsize=(15, 5))
    
    # Show Original
    plt.subplot(1, num_samples + 1, 1)
    plt.imshow(img.resize((128, 128)))
    plt.title("Original (128x128)")
    plt.axis('off')

    # Show Augmented Samples
    print(f"Applying AutoAugment (CIFAR10 policy) to {image_path}...")
    for i in range(num_samples):
        aug_img = viz_transform(img)
        plt.subplot(1, num_samples + 1, i + 2)
        plt.imshow(aug_img)
        plt.title(f"Augmented {i+1}")
        plt.axis('off')

    plt.tight_layout()
    output_path = "augmentation_visualization.png"
    plt.savefig(output_path)
    print(f">>> Visualization saved as: {output_path}")
    print(">>> Open this file to see how AutoAugment transforms your data.")

if __name__ == "__main__":
    # Path found in your directory
    sample_img = r"C:\Users\damja\Desktop\DeepLearning\test\airplane\cifar10-test-10.png"
    visualize_augmentations(sample_img)
