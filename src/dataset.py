import torch
from torchvision import datasets, transforms
import os

class GaussianNoise(object):
    def __init__(self, mean=0., std=1.):
        self.std = std
        self.mean = mean
        
    def __call__(self, tensor):
        return tensor + torch.randn(tensor.size()) * self.std + self.mean
    
    def __repr__(self):
        return self.__class__.__name__ + '(mean={0}, std={1})'.format(self.mean, self.std)

def get_transforms(augmentation_type='standard'):
    base_transform = [
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.47889522, 0.47227842, 0.43047404], 
                             std=[0.24205776, 0.23828046, 0.25874835]) # CINIC-10 stats
    ]
    
    if augmentation_type == 'none':
        return transforms.Compose(base_transform)
        
    elif augmentation_type == 'standard':
        aug_transform = [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomPerspective(distortion_scale=0.2, p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomGrayscale(p=0.1), # Dodajemy szarość jako augmentację, nie jako stały format
            transforms.ToTensor(),
            GaussianNoise(0., 0.05), # Zmniejszyłem nieco szum, bo ColorJitter już mocno modyfikuje obraz
            transforms.Normalize(mean=[0.47889522, 0.47227842, 0.43047404], 
                                 std=[0.24205776, 0.23828046, 0.25874835])
        ]
        return transforms.Compose([transforms.Resize((32, 32))] + aug_transform)
        
    elif augmentation_type == 'advanced':
        aug_transform = [
            transforms.AutoAugment(policy=transforms.AutoAugmentPolicy.CIFAR10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.47889522, 0.47227842, 0.43047404], 
                                 std=[0.24205776, 0.23828046, 0.25874835])
        ]
        return transforms.Compose([transforms.Resize((32, 32))] + aug_transform)
        
    else:
        raise ValueError(f"Unknown augmentation type: {augmentation_type}")

def get_dataloaders(data_dir, batch_size=32, augmentation_type='standard', num_workers=2):
    train_dir = os.path.join(data_dir, 'train')
    valid_dir = os.path.join(data_dir, 'valid')
    test_dir = os.path.join(data_dir, 'test')
    
    train_dataset = datasets.ImageFolder(train_dir, transform=get_transforms(augmentation_type))
    valid_dataset = datasets.ImageFolder(valid_dir, transform=get_transforms('none'))
    test_dataset = datasets.ImageFolder(test_dir, transform=get_transforms('none'))
    
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    valid_loader = torch.utils.data.DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    return train_loader, valid_loader, test_loader, train_dataset.classes
