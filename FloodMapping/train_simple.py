import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import rasterio
import cv2
from flood_segmentation_simple import SimpleUNet


def read_img(path):
    with rasterio.open(path) as src:
        img = src.read(1).astype("float32")
    img = (img - img.min()) / (img.max() - img.min() + 1e-6)
    return img


class SimpleDataset(torch.utils.data.Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self): return len(self.samples)

    def __getitem__(self, i):
        o, s, m = self.samples[i]

        opt = read_img(o)
        sar = read_img(s)
        mask = read_img(m)

        H = min(opt.shape[0], sar.shape[0])
        W = min(opt.shape[1], sar.shape[1])

        opt = cv2.resize(opt, (W, H))
        sar = cv2.resize(sar, (W, H))
        mask = cv2.resize(mask, (W, H))

        img = np.stack([opt, sar], axis=0)
        return torch.from_numpy(img).float(), torch.from_numpy(mask).float()


# ---------------- TRAIN --------------------
def train():
    # list of (optical, sar, mask)
    samples = [
        ("optical1.tif", "sar1.tif", "mask1.tif"),
        ("optical2.tif", "sar2.tif", "mask2.tif")
    ]

    ds = SimpleDataset(samples)
    dl = DataLoader(ds, batch_size=2, shuffle=True)

    model = SimpleUNet(in_ch=2)
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()

    for epoch in range(20):
        for img, mask in dl:
            logits = model(img)
            loss = loss_fn(logits[:,0], mask)

            optim.zero_grad()
            loss.backward()
            optim.step()

        print("Epoch", epoch, "Loss", loss.item())

    torch.save(model.state_dict(), "simple_unet.pth")
    print("Saved simple_unet.pth")


if __name__ == "__main__":
    train()
