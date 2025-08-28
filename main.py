# Import necessary libraries for speech processing and model training
from pathlib import Path
from datasets import load_dataset, Audio, load_from_disk
import os
from glob import glob
from tqdm import tqdm
from datetime import datetime

import numpy as np
import librosa

import torch
from espnet2.bin.s2t_inference import Speech2Text
import espnetez as ez

print("DEBUG: Libraries imported successfully")

# Define hyper parameters for training and directories
print("DEBUG: Setting up hyperparameters and directories")
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
DUMP_DIR = f"./dump"
CSV_DIR = f"./transcription"
EXP_DIR = f"./exp/finetune_full_{timestamp}"
STATS_DIR = f"./exp/stats_finetune_full"

FINETUNE_MODEL = "espnet/owsm_v4_base_102M"

print(f"DEBUG: Using model: {FINETUNE_MODEL}")
print("DEBUG: Full fine-tuning enabled (no LoRA)")

# Load the pretrained model to extract configuration and tokenizer
print("DEBUG: Loading pretrained model to extract configs...")
pretrained_model = Speech2Text.from_pretrained(
    FINETUNE_MODEL,
    beam_size=10,
)  # Load model to extract configs.
print("DEBUG: Pretrained model loaded successfully")

# Extract configuration and tokenizer from pretrained model
pretrain_config = vars(pretrained_model.s2t_train_args)
tokenizer = pretrained_model.tokenizer
converter = pretrained_model.converter
print("DEBUG: Extracted tokenizer and converter from pretrained model")

# Clean up pretrained model from memory
del pretrained_model
print("DEBUG: Pretrained model removed from memory")

# For the configuration, please refer to the last cell in this notebook.
print("DEBUG: Updating finetune configuration...")
finetune_config = ez.config.update_finetune_config(
    's2t',
    pretrain_config,
    f"finetune.yaml"
)
print("DEBUG: Finetune configuration loaded successfully")

# When you don't use yaml file, you can load finetune_config in the following way.
# task_class = ez.task.get_ez_task("s2t")
# default_config = task_class.get_default_config()
# training_config = default_config.update(your_config_in_dict)

# Define model loading function - utility functions for model management


def count_parameters(model):
    """Count the number of trainable parameters in the model"""
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"DEBUG: Counted {param_count} trainable parameters")
    return param_count


def build_model_fn(args):
    """Build and configure the model for full fine-tuning"""
    print("DEBUG: Building model for full fine-tuning...")

    # Load the pretrained model
    print("DEBUG: Loading pretrained model for training...")
    pretrained_model = Speech2Text.from_pretrained(
        FINETUNE_MODEL,
        beam_size=10,
    )
    model = pretrained_model.s2t_model
    model.train()
    print("DEBUG: Model set to training mode")

    # Count trainable parameters (all parameters remain trainable for full fine-tuning)
    trainable_params = count_parameters(model)
    print(
        f'DEBUG: Trainable parameters for full fine-tuning: {trainable_params}')

    return model


def tokenize(text):
    """Convert text to token IDs using the model's tokenizer"""
    tokens = converter.tokens2ids(tokenizer.text2tokens(text))
    token_array = np.array(tokens)
    return token_array


# Dataset loading and preparation
print("DEBUG: Loading datasets...")

scratch_path = "/fs/scratch/PAS2836/lees_stuff"
dataset_path = f"{scratch_path}/librispeech-owsm-v4"

# Check if pre-tokenized dataset exists
if not Path(dataset_path).exists():
    print(f"ERROR: Pre-tokenized dataset not found at {dataset_path}")
    print("Please run: python pre_tokenize_librispeech.py first to create the pre-tokenized dataset")
    exit(1)

# Load pre-tokenized LibriSpeech dataset from disk
print(f"DEBUG: Loading pre-tokenized LibriSpeech dataset from {dataset_path}")
dataset = load_from_disk(dataset_path)

# Use LibriSpeech's standard splits (audio already converted to 16kHz during pre-tokenization)
print("DEBUG: Loading pre-tokenized datasets...")
train_dataset = dataset["train"]
valid_dataset = dataset["validation.clean"]

print(f"DEBUG: Training dataset size: {len(train_dataset)}")
print(f"DEBUG: Validation dataset size: {len(valid_dataset)}")
print(f"DEBUG: Using pre-tokenized dataset (audio already at 16kHz)")

# Define data preprocessing functions for pre-tokenized data
print("DEBUG: Setting up data preprocessing functions for pre-tokenized data...")
data_info = {
    "speech": lambda d: d['audio']['array'],  # Extract audio array
    # Convert list back to numpy array
    "text": lambda d: np.array(d['text_tokens']),
    # Convert list back to numpy array
    "text_prev": lambda d: np.array(d['text_prev_tokens']),
    # Convert list back to numpy array
    "text_ctc": lambda d: np.array(d['text_ctc_tokens']),
}
print("DEBUG: Data preprocessing functions configured for pre-tokenized data")

train_dataset = ez.dataset.ESPnetEZDataset(train_dataset, data_info=data_info)
valid_dataset = ez.dataset.ESPnetEZDataset(valid_dataset, data_info=data_info)

# Initialize the trainer with all configurations
print("DEBUG: Initializing ESPnet trainer...")
trainer = ez.Trainer(
    task='s2t',
    train_config=finetune_config,
    train_dataset=train_dataset,
    valid_dataset=valid_dataset,
    build_model_fn=build_model_fn,  # provide the pre-trained model
    data_info=data_info,
    output_dir=EXP_DIR,
    stats_dir=STATS_DIR,
    ngpu=1
)
print("DEBUG: Trainer initialized successfully")

# Collect statistics from the dataset
print("DEBUG: Collecting dataset statistics...")
trainer.collect_stats()
print("DEBUG: Statistics collection completed")

# Start the training process
print("DEBUG: Starting training process...")
trainer.train()
print("DEBUG: Training completed!")
