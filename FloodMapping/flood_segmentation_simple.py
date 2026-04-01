import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import rasterio
import cv2

# -----------------------------
# 1. Very Simple U-Net
# -----------------------------
class SimpleUNet(nn.Module):
    def __init__(self, in_ch=2, out_ch=1):
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU()
        )
        self.pool = nn.MaxPool2d(2, 2)

        self.enc2 = nn.Sequential(
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU()
        )

        self.up = nn.ConvTranspose2d(32, 16, 2, stride=2)

        self.dec1 = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU()
        )

        self.final = nn.Conv2d(16, out_ch, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        p = self.pool(e1)
        e2 = self.enc2(p)
        up = self.up(e2)

        # make sure size matches
        if up.shape != e1.shape:
            up = F.interpolate(up, size=e1.shape[-2:])

        d1 = self.dec1(torch.cat([e1, up], dim=1))
        return self.final(d1)


# -----------------------------
# 2. Read and normalize a TIFF
# -----------------------------
def read_tiff(path):
    with rasterio.open(path) as src:
        img = src.read(1).astype("float32")
        img = (img - np.min(img)) / (np.max(img) - np.min(img) + 1e-6)
    return img


# -----------------------------
# 3. Predict flood mask
# -----------------------------
def predict(optical_tif, sar_tif, checkpoint, out_mask="flood_mask.tif"):

    # load and normalize
    opt = read_tiff(optical_tif)
    sar = read_tiff(sar_tif)

    # resize to same shape
    H = min(opt.shape[0], sar.shape[0])
    W = min(opt.shape[1], sar.shape[1])
    opt = cv2.resize(opt, (W, H))
    sar = cv2.resize(sar, (W, H))

    # make 2-channel input
    img = np.stack([opt, sar], axis=0)
    img_t = torch.from_numpy(img).unsqueeze(0)

    # model
    model = SimpleUNet(in_ch=2)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.eval()

    with torch.no_grad():
        logits = model(img_t)
        mask = torch.sigmoid(logits)[0, 0].numpy()

    # threshold
    flood = (mask > 0.5).astype("uint8")

    # save result
    with rasterio.open(optical_tif) as src:
        meta = src.meta
    meta.update({"count": 1, "dtype": "uint8"})

    with rasterio.open(out_mask, "w", **meta) as dst:
        dst.write(flood, 1)

    print("Saved flood mask to:", out_mask)


# -----------------------------
# 4. Run Example
# -----------------------------
if __name__ == "__main__":
    # Example:
    # python flood_segmentation_simple.py

    optical = "optical.tif"       # <-- your optical image
    sar = "sar.tif"               # <-- your SAR image
    checkpoint = "simple_unet.pth"  # <-- your trained model
    
    predict(optical, sar, checkpoint)
