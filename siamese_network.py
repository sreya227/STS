import random
import h5py
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as T
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix

# ------------------ Helpers ------------------
def gray_to_rgb(x):
    if x.shape[0] == 1:
        return x.repeat(3, 1, 1)
    return x

# ------------------ Models ------------------
class SiameseNetwork(torch.nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, x1, x2):
        emb1 = self.backbone(x1)
        emb2 = self.backbone(x2)
        return emb1, emb2

class ContrastiveLoss(torch.nn.Module):
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, dist, labels):
        loss = labels * dist.pow(2) + (1 - labels) * F.relu(self.margin - dist).pow(2)
        return loss.mean()

# ------------------ Dataset ------------------
class H5PairDataset(Dataset):
    def __init__(self, h5_path="patient_images_lowres.h5",
                 csv_path="study_list.csv",
                 group_prefix="ct_data",
                 input_size=224,
                 transforms=None,
                 positive_prob=0.5):
        self.h5_path = h5_path
        self.csv_path = csv_path
        self.group_prefix = group_prefix
        self.input_size = input_size
        self.positive_prob = positive_prob

        df = pd.read_csv(self.csv_path)
        pid_col = "Patient ID"
        label_col = "Histological type"
        if pid_col not in df.columns or label_col not in df.columns:
            raise ValueError(f"CSV missing required columns. Found: {df.columns.tolist()}")
        self.patient_to_type = {str(row[pid_col]): str(row[label_col]) for _, row in df.iterrows()}

        # verify HDF5
        self.patient_slice_counts = {}
        with h5py.File(self.h5_path, "r") as h5f:
            for pid in self.patient_to_type.keys():
                key = f"{self.group_prefix}/{pid}"
                if key in h5f:
                    ds = h5f[key]
                    self.patient_slice_counts[pid] = ds.shape[0]

        self.patients = list(self.patient_slice_counts.keys())

        # group by histology
        self.type_to_patients = {}
        for pid in self.patients:
            t = self.patient_to_type[pid]
            self.type_to_patients.setdefault(t, []).append(pid)

        if transforms is None:
            self.transforms = T.Compose([
                T.Resize((self.input_size, self.input_size)),
                T.RandomHorizontalFlip(),
                T.RandomVerticalFlip(),
                T.RandomRotation(10),
                T.ToTensor(),
                T.Lambda(gray_to_rgb),
                T.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
            ])
        else:
            self.transforms = transforms

    def __len__(self):
        return 10000  # arbitrary large number

    def _get_slice(self, pid, slice_idx):
        key = f"{self.group_prefix}/{pid}"
        with h5py.File(self.h5_path, "r") as h5f:
            arr = h5f[key][slice_idx]
        arr = np.asarray(arr)
        if arr.dtype != np.uint8:
            arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-5) * 255
            arr = arr.astype(np.uint8)
        return Image.fromarray(arr)

    def __getitem__(self, idx):
        p1 = random.choice(self.patients)
        t1 = self.patient_to_type[p1]
        if random.random() < self.positive_prob:
            p2 = random.choice(self.type_to_patients[t1])
            label = 1.0
        else:
            other_types = [t for t in self.type_to_patients if t != t1]
            t2 = random.choice(other_types)
            p2 = random.choice(self.type_to_patients[t2])
            label = 0.0

        s1 = random.randint(0, self.patient_slice_counts[p1]-1)
        s2 = random.randint(0, self.patient_slice_counts[p2]-1)

        img1 = self._get_slice(p1, s1)
        img2 = self._get_slice(p2, s2)

        x1 = self.transforms(img1)
        x2 = self.transforms(img2)

        return x1, x2, torch.tensor(label, dtype=torch.float32)

# ------------------ Training ------------------
def train_save_model():
    from vit_feature_extractor import ViTFeatureExtractor  # backbone

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    dataset = H5PairDataset(h5_path="patient_images_lowres.h5", csv_path="study_list.csv")
    loader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=2)

    backbone = ViTFeatureExtractor()
    model = SiameseNetwork(backbone).to(device)
    criterion = ContrastiveLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    epochs = 3
    for epoch in range(epochs):
        total_loss = 0.0
        for batch_idx, (x1, x2, labels) in enumerate(loader):
            x1, x2, labels = x1.to(device), x2.to(device), labels.to(device)
            optimizer.zero_grad()
            emb1, emb2 = model(x1, x2)
            emb1 = F.normalize(emb1, p=2, dim=1)
            emb2 = F.normalize(emb2, p=2, dim=1)
            dist = F.pairwise_distance(emb1, emb2)
            loss = criterion(dist, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            if batch_idx % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs} | Batch {batch_idx} | Loss {loss.item():.4f}")
        print(f"Epoch {epoch+1} avg loss: {total_loss/(batch_idx+1):.4f}")

    # Save trained model
    torch.save(model.state_dict(), "siamese_vit_model.pth")
    print("Model saved as siamese_vit_model.pth")

# ------------------ Evaluation ------------------
def evaluate_model():
    from vit_feature_extractor import ViTFeatureExtractor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = H5PairDataset(h5_path="patient_images_lowres.h5", csv_path="study_list.csv")
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    backbone = ViTFeatureExtractor()
    model = SiameseNetwork(backbone).to(device)
    model.load_state_dict(torch.load("siamese_vit_model.pth", map_location=device))
    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():
        for x1, x2, labels in loader:
            x1, x2 = x1.to(device), x2.to(device)
            emb1, emb2 = model(x1, x2)
            emb1 = F.normalize(emb1, p=2, dim=1)
            emb2 = F.normalize(emb2, p=2, dim=1)
            dist = F.pairwise_distance(emb1, emb2)
            prob = torch.sigmoid(1 - dist)  # higher similarity -> closer to 1
            y_true.append(labels.item())
            y_pred.append(prob.item())

    y_pred_labels = [1 if p > 0.5 else 0 for p in y_pred]

    acc = accuracy_score(y_true, y_pred_labels)
    auc = roc_auc_score(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_labels).ravel()
    sens = tp / (tp + fn)
    spec = tn / (tn + fp)

    print(f"Evaluation results -> ACC: {acc:.4f}, AUC: {auc:.4f}, Sensitivity: {sens:.4f}, Specificity: {spec:.4f}")

# ------------------ Run ------------------
if __name__ == "__main__":
    train_save_model()     # Train once and save
    evaluate_model()       # Evaluate on same dataset (replace with test set if available)
