import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets
import os
import numpy as np
from tqdm import tqdm

from src.dataset import get_transforms
from src.models import ResNetBaseline
from src.siamese import SiameseDataset, ContrastiveLoss

class SiameseNetwork(nn.Module):
    def __init__(self):
        super(SiameseNetwork, self).__init__()
        # Używamy ResNet jako enkodera cech (embeddingów)
        base_resnet = ResNetBaseline(num_classes=10)
        self.encoder = nn.Sequential(
            base_resnet.conv1,
            base_resnet.bn1,
            nn.ReLU(inplace=True),
            base_resnet.layer1,
            base_resnet.layer2,
            base_resnet.layer3,
            base_resnet.layer4,
            nn.AdaptiveAvgPool2d((1, 1))
        )

    def forward_once(self, x):
        output = self.encoder(x)
        output = output.view(output.size(0), -1)
        return output

    def forward(self, input1, input2):
        output1 = self.forward_once(input1)
        output2 = self.forward_once(input2)
        return output1, output2

def get_args():
    parser = argparse.ArgumentParser(description="Siamese Network Training on CINIC-10")
    parser.add_argument('--data_dir', type=str, default='.', help="Path to CINIC-10 dataset")
    parser.add_argument('--epochs', type=int, default=10, help="Number of training epochs")
    parser.add_argument('--batch_size', type=int, default=64, help="Batch size")
    parser.add_argument('--lr', type=float, default=0.0005, help="Learning rate")
    parser.add_argument('--pairs', type=int, default=10000, help="Number of pairs to generate per epoch")
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    return parser.parse_args()

def evaluate_one_shot(model, dataset, device, n_trials=50):
    model.eval()
    correct = 0
    targets = np.array(dataset.targets)
    
    print(f"\n>>> Ewaluacja One-Shot ({n_trials} prób)...")
    for _ in range(n_trials):
        # 1. Losujemy obrazek testowy
        test_idx = np.random.randint(len(dataset))
        test_img, test_label = dataset[test_idx]
        test_img = test_img.unsqueeze(0).to(device)
        
        with torch.no_grad():
            test_embedding = model.forward_once(test_img)
        
        # 2. Porównujemy z 10 wzorcami (jeden na każdą klasę)
        distances = []
        for c in range(10):
            c_indices = np.where(targets == c)[0]
            example_idx = np.random.choice(c_indices)
            example_img, _ = dataset[example_idx]
            example_img = example_img.unsqueeze(0).to(device)
            
            with torch.no_grad():
                example_embedding = model.forward_once(example_img)
                dist = torch.nn.functional.pairwise_distance(test_embedding, example_embedding)
                distances.append(dist.item())
        
        # 3. Klasyfikujemy do najbliższego wzorca
        pred_label = np.argmin(distances)
        if pred_label == test_label:
            correct += 1
            
    accuracy = correct / n_trials
    return accuracy

def main():
    args = get_args()
    print(f"\nRozpoczynanie treningu sieci syjamskiej na {args.device}")
    
    # 1. Przygotowanie danych
    transform = get_transforms('none')
    train_raw = datasets.ImageFolder(os.path.join(args.data_dir, 'train'), transform=transform)
    siamese_train = SiameseDataset(train_raw, num_pairs=args.pairs)
    train_loader = DataLoader(siamese_train, batch_size=args.batch_size, shuffle=True)

    # 2. Inicjalizacja modelu
    model = SiameseNetwork().to(args.device)
    criterion = ContrastiveLoss(margin=2.0)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # 3. Pętla treningowa
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        
        for img1, img2, label in pbar:
            img1, img2, label = img1.to(args.device), img2.to(args.device), label.to(args.device)
            
            optimizer.zero_grad()
            out1, out2 = model(img1, img2)
            loss = criterion(out1, out2, label)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
        avg_loss = running_loss / len(train_loader)
        
        # Ewaluacja po każdej epoce
        one_shot_acc = evaluate_one_shot(model, train_raw, args.device, n_trials=100)
        print(f"Epoch {epoch+1} Summary - Loss: {avg_loss:.4f}, One-Shot Acc: {one_shot_acc*100:.2f}%\n")

    print("Trening zakończony!")
    # torch.save(model.state_dict(), "siamese_model.pth")

if __name__ == '__main__':
    main()
