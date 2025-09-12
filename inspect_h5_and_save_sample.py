# inspect_h5_and_save_sample.py
import os
import h5py
import numpy as np
from PIL import Image
import pandas as pd
import re

# EDIT THESE (but defaults point to your current filenames)
H5_FILES = [
    "lab_petct_vox_5.00mm.h5",
    "patient_images_lowres.h5"
]
CSV_FILE = "study_list.csv"
OUTPUT_SAMPLE_DIR = "h5_sample_images"

os.makedirs(OUTPUT_SAMPLE_DIR, exist_ok=True)

def sanitize_name(n):
    return re.sub(r'[^0-9A-Za-z_.-]', '_', n)

def norm_to_uint8(arr):
    arr = np.asarray(arr)
    if arr.size == 0:
        return None
    # collapse to 2D if it's more than 2D by taking the middle slice of the first axis
    if arr.ndim > 2:
        # take middle index of first axis
        idx = arr.shape[0] // 2
        arr = arr[idx]
    # convert floats/ints to uint8 by linear scaling
    a_min = float(arr.min())
    a_max = float(arr.max())
    if a_max == a_min:
        out = np.zeros_like(arr, dtype=np.uint8)
    else:
        out = (255.0 * (arr - a_min) / (a_max - a_min)).astype(np.uint8)
    return out

def print_h5_structure(path):
    print(f"\n--- Inspecting HDF5: {path} ---")
    try:
        with h5py.File(path, "r") as f:
            def visitor(name, obj):
                try:
                    shape = getattr(obj, "shape", None)
                    dtype = getattr(obj, "dtype", None)
                    print(f"{name:60} shape={shape} dtype={dtype}")
                except Exception as e:
                    print(f"{name:60} (error reading shape/dtype: {e})")
            f.visititems(visitor)
    except Exception as e:
        print(f"Failed to open {path}: {e}")

def find_image_datasets(path, top_n=10):
    candidates = []
    try:
        with h5py.File(path, "r") as f:
            for name, obj in f.items():
                # recursively search
                for subname in f[name].keys() if hasattr(f[name], 'keys') else []:
                    pass
            # use visititems to collect arrays with ndim >= 2
            def visitor(name, obj):
                if hasattr(obj, "shape"):
                    shp = obj.shape
                    if isinstance(shp, tuple) and len(shp) >= 2:
                        candidates.append((name, shp, getattr(obj, "dtype", None)))
            f.visititems(visitor)
    except Exception as e:
        print(f"Error scanning {path}: {e}")
    # sort candidates by size (descending) and return top_n
    candidates_sorted = sorted(candidates, key=lambda t: np.prod(t[1]), reverse=True)
    return candidates_sorted[:top_n]

def save_sample_image_from_dataset(h5path, ds_name):
    try:
        with h5py.File(h5path, "r") as f:
            ds = f[ds_name]
            # read a small slice safely (do not load whole huge arrays if possible)
            # If dataset is >=3D, we take middle slice along first axis
            if ds.ndim >= 3:
                idx = ds.shape[0] // 2
                arr = ds[idx]
            else:
                # take first item or the full 2D array
                arr = ds[0] if ds.ndim == 3 and ds.shape[0] > 1 else ds[()]
            img = norm_to_uint8(arr)
            if img is None:
                print(f"  -> dataset {ds_name} is empty, skipping")
                return None
            # if grayscale 2D -> fine; if 3-ch already handled by norm_to_uint8 slice
            outname = os.path.join(OUTPUT_SAMPLE_DIR, sanitize_name(os.path.basename(h5path)) + "__" + sanitize_name(ds_name) + ".png")
            Image.fromarray(img).save(outname)
            print(f"  -> saved sample image: {outname} (shape {img.shape})")
            return outname
    except Exception as e:
        print(f"  Error saving sample from {ds_name}: {e}")
        return None

# Run inspection
for hf in H5_FILES:
    if os.path.exists(hf):
        print_h5_structure(hf)
        candidates = find_image_datasets(hf, top_n=8)
        if candidates:
            print(f"\nTop image-like datasets in {hf}:")
            for name, shape, dtype in candidates:
                print(" ", name, "shape=", shape, "dtype=", dtype)
            # save samples for up to 3 top candidates
            for name, shape, dtype in candidates[:3]:
                save_sample_image_from_dataset(hf, name)
        else:
            print(f"No image-like datasets found in {hf}.")
    else:
        print(f"File not found: {hf}")

# Print study_list.csv head
print("\n--- study_list.csv preview ---")
if os.path.exists(CSV_FILE):
    try:
        df = pd.read_csv(CSV_FILE)
        print(df.head(10).to_string())
        print("\nColumns:", list(df.columns))
    except Exception as e:
        print("Failed to read study_list.csv:", e)
else:
    print("study_list.csv not found in current directory.")
