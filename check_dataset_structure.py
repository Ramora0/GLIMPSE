from datasets import load_from_disk
from pathlib import Path

scratch_path = "/fs/scratch/PAS2836/lees_stuff"
dataset_path = f"{scratch_path}/librispeech-full"

if Path(dataset_path).exists():
    print(f"Loading dataset from {dataset_path}")
    dataset = load_from_disk(dataset_path)
    
    print("\n=== Dataset Structure ===")
    print(f"Available splits: {list(dataset.keys())}")
    
    for split_name, split_data in dataset.items():
        print(f"\n{split_name}:")
        print(f"  Size: {len(split_data)}")
        print(f"  Features: {split_data.features}")
        if len(split_data) > 0:
            print(f"  Sample: {split_data[0]}")
else:
    print(f"Dataset not found at {dataset_path}")