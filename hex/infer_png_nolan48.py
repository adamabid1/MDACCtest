
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from timm.data.constants import (
    IMAGENET_INCEPTION_MEAN,
    IMAGENET_INCEPTION_STD,
)
from musk import modeling
from hex_architecture import CustomModel

NUM_MARKERS = 48

BIOMARKERS = {
    1: "DAPI", 2: "FOXP3", 3: "CDX2", 4: "CD8",
    5: "p53", 6: "GATA3", 7: "CD45", 8: "HLA-DR",
    9: "PD-L1", 10: "Ki67", 11: "CD45RA", 12: "CD4",
    13: "CD21", 14: "MUC1", 15: "CD30", 16: "CD2",
    17: "Vimentin", 18: "CD20", 19: "Na-K-ATPase",
    20: "CD5", 21: "IDO1", 22: "PanCK", 23: "CD56",
    24: "aSMA", 25: "BCL2", 26: "CD25",
    27: "Collagen IV", 28: "CD11c", 29: "PD-1",
    30: "Granzyme B", 31: "EGFR", 32: "VISTA",
    33: "CD15", 34: "CD194", 35: "MMP9",
    36: "Synaptophysin", 37: "CD7", 38: "CD3",
    39: "Chromogranin A", 40: "CD163", 41: "CD57",
    42: "CD45RO", 43: "CD68", 44: "CD31",
    45: "Podoplanin", 46: "CD34", 47: "CD38",
    48: "CD138",
}


class PNGDataset(Dataset):
    def __init__(self, image_dir):
        self.paths = sorted(Path(image_dir).rglob("*.png"))

        self.transform = transforms.Compose([
            transforms.Resize((384, 384)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=IMAGENET_INCEPTION_MEAN,
                std=IMAGENET_INCEPTION_STD,
            ),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        image = Image.open(path).convert("RGB")
        return self.transform(image), str(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--image-dir",
        default="hex/sample_data/he_patches",
    )
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/hex_nolan48/hex_nolan48.pt",
    )
    parser.add_argument(
        "--output",
        default="results/nolan48_predictions.csv",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cpu")
    print("Using device:", device)

    dataset = PNGDataset(args.image_dir)

    if len(dataset) == 0:
        raise RuntimeError("No PNG images found.")

    print("Images found:", len(dataset))

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = CustomModel(
        visual_output_dim=1024,
        num_outputs=NUM_MARKERS,
    )

    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    incompat = model.load_state_dict(checkpoint, strict=False)

    print("Missing keys:", len(incompat.missing_keys))
    print("Unexpected keys:", len(incompat.unexpected_keys))

    model.eval()

    rows = []

    with torch.inference_mode():
        for batch_index, (images, paths) in enumerate(loader):
            predictions, _ = model(images)
            predictions = predictions.cpu().numpy()

            for path, prediction in zip(paths, predictions):
                row = {"image": path}

                for channel, name in BIOMARKERS.items():
                    row[name] = float(prediction[channel - 1])

                rows.append(row)

            print(
                f"Processed {min((batch_index + 1) * args.batch_size, len(dataset))}"
                f"/{len(dataset)}"
            )

    Path(args.output).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    pd.DataFrame(rows).to_csv(args.output, index=False)

    print("Inference complete.")
    print("Saved predictions:", args.output)


if __name__ == "__main__":
    main()
