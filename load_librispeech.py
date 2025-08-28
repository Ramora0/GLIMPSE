import aiohttp
from datasets import load_dataset, concatenate_datasets
from pathlib import Path

scratch_path = "/fs/scratch/PAS2836/lees_stuff"
save_path = f"{scratch_path}/librispeech"

print("DEBUG: Starting LibriSpeech dataset download...")

dataset = load_dataset("openslr/librispeech_asr", download_mode="force_redownload", storage_options={
    'client_kwargs': {'timeout': aiohttp.ClientTimeout(total=60*60*24)}
})

print("DEBUG: Dataset downloaded successfully")
print(f"DEBUG: Available splits: {list(dataset.keys())}")

dataset = dataset.remove_columns(["file", "speaker_id", "chapter_id", "id"])

print("DEBUG: Combining training splits...")
combined_train = concatenate_datasets([
    dataset["train.clean.100"],
    dataset["train.clean.360"],
    dataset["train.other.500"]
])
dataset["train"] = combined_train

del dataset["train.clean.100"]
del dataset["train.clean.360"]
del dataset["train.other.500"]
del dataset["test.other"]
del dataset["validation.other"]

print(f"DEBUG: Final dataset structure: {list(dataset.keys())}")
print(f"DEBUG: Training samples: {len(dataset['train'])}")
print(f"DEBUG: Validation samples: {len(dataset['validation.clean'])}")
print(f"DEBUG: Test samples: {len(dataset['test.clean'])}")

Path(scratch_path).mkdir(parents=True, exist_ok=True)
print(f"DEBUG: Saving dataset to {save_path}")
dataset.save_to_disk(save_path)
print("DEBUG: Dataset saved successfully!")
