import os
import pickle
from typing import Iterator, Optional, List, Sized, Union, Iterable, Any
import numpy as np
from ..data_basic import Dataset

class CIFAR10Dataset(Dataset):
    def __init__(
        self,
        base_folder: str,
        train: bool,
        p: Optional[int] = 0.5,
        transforms: Optional[List] = None
    ):
        """
        Parameters:
        base_folder - cifar-10-batches-py folder filepath
        train - bool, if True load training dataset, else load test dataset
        Divide pixel values by 255. so that images are in 0-1 range.
        Attributes:
        X - numpy array of images
        y - numpy array of labels
        """
        ### BEGIN YOUR SOLUTION
        super().__init__(transforms)
        self.p = p
        names = [f"data_batch_{i}" for i in range(1, 6)] if train else ["test_batch"]
        images, labels = [], []
        for name in names:
            with open(os.path.join(base_folder, name), "rb") as stream:
                batch = pickle.load(stream, encoding="bytes")
            images.append(np.asarray(batch[b"data"], dtype=np.uint8))
            labels.extend(batch[b"labels"])
        self.X = np.concatenate(images).astype(np.float32).reshape(-1, 3, 32, 32) / 255.0
        self.y = np.asarray(labels, dtype=np.uint8)
        if len(self.X) != len(self.y):
            raise ValueError("CIFAR image/label count mismatch")
        ### END YOUR SOLUTION

    def __getitem__(self, index) -> object:
        """
        Returns the image, label at given index
        Image should be of shape (3, 32, 32)
        """
        ### BEGIN YOUR SOLUTION
        images = self.X[index]
        if self.transforms:
            if images.ndim == 3:
                images = self.apply_transforms(images.transpose(1, 2, 0)).transpose(2, 0, 1)
            else:
                images = np.stack([self.apply_transforms(image.transpose(1, 2, 0)).transpose(2, 0, 1)
                                   for image in images])
        return images, self.y[index]
        ### END YOUR SOLUTION

    def __len__(self) -> int:
        """
        Returns the total number of examples in the dataset
        """
        ### BEGIN YOUR SOLUTION
        return len(self.y)
        ### END YOUR SOLUTION
