from typing import List, Optional
from ..data_basic import Dataset
import gzip
import struct
import numpy as np

class MNISTDataset(Dataset):
    def __init__(
        self,
        image_filename: str,
        label_filename: str,
        transforms: Optional[List] = None,
    ):
        ### BEGIN YOUR SOLUTION
        super().__init__(transforms)
        with gzip.open(image_filename, 'rb') as f:
            _magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
            X = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, rows * cols)
            X = X.astype(np.float32) / 255.0
        with gzip.open(label_filename, 'rb') as f:
            _magic, num = struct.unpack(">II", f.read(8))
            y = np.frombuffer(f.read(), dtype=np.uint8)
        self.X = X
        self.y = y
        ### END YOUR SOLUTION

    def __getitem__(self, index) -> object:
        ### BEGIN YOUR SOLUTION
        X = self.X[index]
        y = self.y[index]
        if self.transforms:
            if X.ndim == 1:
                img = X.reshape(28, 28, 1)
                img = self.apply_transforms(img)
                X = img.reshape(-1)
            else:
                X = np.stack([
                    self.apply_transforms(row.reshape(28, 28, 1)).reshape(-1)
                    for row in X
                ])
        return X, y
        ### END YOUR SOLUTION

    def __len__(self) -> int:
        ### BEGIN YOUR SOLUTION
        return len(self.X)
        ### END YOUR SOLUTION