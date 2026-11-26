import torch

from torchvision.datasets import MNIST, CIFAR10, ImageFolder, FashionMNIST
import torchvision.transforms as transforms

import dmlcloud as dml


def map_classes_to_indices(dataset: ImageFolder) -> dict[int, list[int]]:
    class_to_indices = {}
    for idx, label in enumerate(dataset.targets):
        if isinstance(label, torch.Tensor):
            label = label.item()
        if label not in class_to_indices:
            class_to_indices[label] = []
        class_to_indices[label].append(idx)
    return class_to_indices


class ClassBatchSampler(torch.utils.data.Sampler):
    def __init__(self,
            dataset: ImageFolder,
            batch_size: int = 32, 
            classes_per_batch: int = 1, 
            max_classes: int | None = None,
            rank: int | None = None,
            world_size: int | None = None,
            seed: int = 0,
        ):
        self.dataset = dataset
        self.classes_per_batch = classes_per_batch
        self.batch_size = batch_size
        self.rank = rank if rank is not None else dml.rank()
        self.world_size = world_size if world_size is not None else dml.world_size()
        self.seed = seed

        if batch_size % classes_per_batch != 0:
            raise ValueError('batch_size must be divisible by classes_per_batch')

        # group indices by class
        self.class_to_indices = map_classes_to_indices(dataset)
        self.num_classes = len(self.class_to_indices)
        self.max_classes = max_classes if max_classes is not None else self.num_classes
        if self.max_classes > self.num_classes:
            raise ValueError(f'max_classes must be less than or equal to the number of classes in the dataset ({self.num_classes})')
        
        self.rng = torch.Generator()
        self.rng.manual_seed(seed)

    @property
    def num_batches(self):
        num_samples = len(self.dataset)
        samples_per_class = num_samples / self.num_classes
        effective_samples = int(samples_per_class * self.max_classes)
        return effective_samples // self.batch_size

    def __iter__(self):
        num_batches = self.num_batches - self.num_batches % self.world_size  # make evenly divisible by world size 
        class_list = torch.randint(
            low=0, 
            high=self.max_classes, 
            size=(num_batches, self.classes_per_batch), 
            generator=self.rng,
            device='cpu'
        )
        class_list = class_list[self.rank::self.world_size]  # split by rank

        samples_per_class = self.batch_size // self.classes_per_batch
        
        batches = []
        for classes in class_list:
            batch_indices = []
            for cls in classes:
                sample_indices = self.class_to_indices[cls.item()]
                random_indices = torch.randint(
                    low=0, 
                    high=len(sample_indices), 
                    size=(samples_per_class * self.world_size,), 
                    generator=self.rng,
                    device='cpu'
                )
                random_indices = random_indices[self.rank::self.world_size]  # split by sample rank
                batch_indices.extend([sample_indices[i] for i in random_indices])
            batches.append(batch_indices)

        assert len(batches) == len(self)
        yield from batches

    def __len__(self):
        return self.num_batches // self.world_size



def mnist_dataset(path: str | None = None, seed: int = 0):
    if path is None:
        path = './data'
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),  # [-1, 1]
    ])
    train_dataset = MNIST(root=path, train=True, download=True, transform=transform)
    val_dataset = MNIST(root=path, train=False, download=True, transform=transform)
    return train_dataset, val_dataset


def cifar10_dataset(path: str | None = None, seed: int = 0):
    if path is None:
        path = './data'
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),  # [-1, 1]
    ])
    train_dataset = CIFAR10(root=path, train=True, download=True, transform=transform)
    val_dataset = CIFAR10(root=path, train=False, download=True, transform=transform)
    return train_dataset, val_dataset

def fashion_mnist_dataset(path: str | None = None, seed: int = 0):
    if path is None:
        path = './data'
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),  # [-1, 1]
    ])
    train_dataset = FashionMNIST(root=path, train=True, download=True, transform=transform)
    val_dataset = FashionMNIST(root=path, train=False, download=True, transform=transform)
    return train_dataset, val_dataset


_factories = {
    'mnist': mnist_dataset,
    'fashion': fashion_mnist_dataset,
    'cifar10': cifar10_dataset,
}


def get_dataset(name: str, path: str | None = None, seed: int = 0):
    factory = _factories.get(name)
    if factory is None:
        raise ValueError(f'Unknown dataset: {name}. Available datasets: {list(_factories.keys())}')
    return factory(path, seed)