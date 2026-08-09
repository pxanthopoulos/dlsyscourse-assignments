import sys

sys.path.append("../python")
import needle as ndl
import needle.nn as nn
import numpy as np
import time
import os

np.random.seed(0)
# MY_DEVICE = ndl.backend_selection.cuda()


def ResidualBlock(dim, hidden_dim, norm=nn.BatchNorm1d, drop_prob=0.1):
    ### BEGIN YOUR SOLUTION
    linear1 = nn.Linear(dim, hidden_dim)
    norm1 = norm(hidden_dim)
    relu1 = nn.ReLU()
    drop = nn.Dropout(drop_prob)
    linear2 = nn.Linear(hidden_dim, dim)
    norm2 = norm(dim)
    seq = nn.Sequential(linear1, norm1, relu1, drop, linear2, norm2)
    relu2 = nn.ReLU()
    return nn.Sequential(nn.Residual(seq), relu2)
    ### END YOUR SOLUTION


def MLPResNet(
    dim,
    hidden_dim=100,
    num_blocks=3,
    num_classes=10,
    norm=nn.BatchNorm1d,
    drop_prob=0.1,
):
    ### BEGIN YOUR SOLUTION
    layers = []
    layers.append(nn.Linear(dim, hidden_dim))
    layers.append(nn.ReLU())
    for _ in range(num_blocks):
        layers.append(ResidualBlock(hidden_dim, hidden_dim // 2, norm, drop_prob))
    layers.append(nn.Linear(hidden_dim, num_classes))
    return nn.Sequential(*layers)
    ### END YOUR SOLUTION


def epoch(dataloader, model, opt=None):
    np.random.seed(4)
    ### BEGIN YOUR SOLUTION
    if opt is not None:
        model.train()
    else:
        model.eval()
    total_loss = 0
    total_correct = 0
    for X, y in dataloader:
        X = X.reshape((X.shape[0], -1))
        y_pred = model(X)
        loss = nn.SoftmaxLoss()(y_pred, y)
        total_loss += loss.numpy() * X.shape[0]
        total_correct += (y_pred.numpy().argmax(axis=1) == y.numpy()).sum()
        if opt is not None:
            opt.reset_grad()
            loss.backward()
            opt.step()
    avg_loss = total_loss / len(dataloader.dataset)
    error_rate = 1 - total_correct / len(dataloader.dataset)
    return error_rate, avg_loss
    ### END YOUR SOLUTION


def train_mnist(
    batch_size=100,
    epochs=10,
    optimizer=ndl.optim.Adam,
    lr=0.001,
    weight_decay=0.001,
    hidden_dim=100,
    data_dir="data",
    num_blocks=3,
    num_classes=10,
    norm=nn.BatchNorm1d,
    drop_prob=0.1,
    train_transforms=None,
    test_transforms=None,
    seed=4,
    **optimizer_kwargs,
):
    np.random.seed(seed)
    ### BEGIN YOUR SOLUTION
    train_dataset = ndl.data.MNISTDataset(
        os.path.join(data_dir, "train-images-idx3-ubyte.gz"),
        os.path.join(data_dir, "train-labels-idx1-ubyte.gz"),
        transforms=train_transforms,
    )
    test_dataset = ndl.data.MNISTDataset(
        os.path.join(data_dir, "t10k-images-idx3-ubyte.gz"),
        os.path.join(data_dir, "t10k-labels-idx1-ubyte.gz"),
        transforms=test_transforms,
    )

    train_dataloader = ndl.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_dataloader = ndl.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model = MLPResNet(
        train_dataset.X.shape[1],
        hidden_dim=hidden_dim,
        num_blocks=num_blocks,
        num_classes=num_classes,
        norm=norm,
        drop_prob=drop_prob,
    )
    opt = optimizer(model.parameters(), lr=lr, weight_decay=weight_decay, **optimizer_kwargs)

    for epoch_num in range(epochs):
        train_error, train_loss = epoch(train_dataloader, model, opt)
        print(f"Epoch {epoch_num + 1}/{epochs}: Train Loss: {train_loss:.4f}, Train Error: {train_error:.4f}")
    test_error, test_loss = epoch(test_dataloader, model, None)
    print(f"Test Loss: {test_loss:.4f}, Test Error: {test_error:.4f}")
    return (train_error, train_loss, test_error, test_loss)
    ### END YOUR SOLUTION


if __name__ == "__main__":
    train_mnist(data_dir="../data")
