import numpy as np
import torch
from PIL import Image

MODELS = {
    "LUCAS-Tri": "lukeingawesome/LUCAS-Tri",
    "LUCAS-CT": "lukeingawesome/LUCAS-CT",
    "LUCAS-Report": "lukeingawesome/LUCAS-Report",
}
IMAGE_SIZE = 560
MEAN, STD = 0.5307, 0.2583


def pad_square(image):
    image = image.convert("RGB")
    w, h = image.size
    if w == h:
        return image
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    canvas.paste(image, ((side - w) // 2, (side - h) // 2))
    return canvas


def preprocess(image):
    image = pad_square(image).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return (torch.from_numpy(array).permute(2, 0, 1) - MEAN) / STD


def load_encoder(name_or_path, device="cpu"):
    from transformers import Dinov2Model
    source = MODELS.get(name_or_path, name_or_path)
    return Dinov2Model.from_pretrained(source).eval().to(device)


@torch.no_grad()
def encode(model, pixel_values):
    tokens = model(pixel_values=pixel_values, interpolate_pos_encoding=True).last_hidden_state
    features = torch.cat([tokens[:, 0], tokens[:, 1:].mean(1)], dim=1).float()
    return torch.nn.functional.normalize(features, dim=1)


def extract_features(model, paths, device="cpu", batch_size=32, num_workers=4, bf16=True):
    """bf16=True (the paper setting) runs in bfloat16 on a GPU; float32 is used on CPU or when bf16=False."""
    from torch.utils.data import DataLoader, Dataset

    class Images(Dataset):
        def __len__(self):
            return len(paths)

        def __getitem__(self, i):
            with Image.open(paths[i]) as image:
                return preprocess(image)

    loader = DataLoader(Images(), batch_size=batch_size, num_workers=num_workers)
    dtype = torch.bfloat16 if bf16 and str(device).startswith("cuda") else torch.float32
    out = []
    for batch in loader:
        with torch.autocast(torch.device(device).type, dtype=dtype, enabled=dtype == torch.bfloat16):
            out.append(encode(model, batch.to(device)).cpu())
    return torch.cat(out).numpy()
