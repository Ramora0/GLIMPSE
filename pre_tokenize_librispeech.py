#!/usr/bin/env python3
"""
Pre-tokenize LibriSpeech dataset for OWSM training.
This script loads the LibriSpeech dataset, tokenizes all text using OWSM tokenizer,
and saves a new dataset with pre-tokenized data to speed up training.
"""

from pathlib import Path
from datasets import load_from_disk, Audio
from tqdm import tqdm
import numpy as np
from espnet2.bin.s2t_inference import Speech2Text


def main():
    print("DEBUG: Starting LibriSpeech pre-tokenization for OWSM...")

    # Configuration
    FINETUNE_MODEL = "espnet/owsm_v4_base_102M"
    scratch_path = "/fs/scratch/PAS2836/lees_stuff"
    input_dataset_path = f"{scratch_path}/librispeech"
    output_dataset_path = f"{scratch_path}/librispeech-owsm-v4"

    # Check if input dataset exists
    if not Path(input_dataset_path).exists():
        print(f"ERROR: Dataset not found at {input_dataset_path}")
        print("Please run: python load_librispeech.py first to download the dataset")
        exit(1)

    # Load the pretrained model to extract tokenizer
    print("DEBUG: Loading pretrained model to extract tokenizer...")
    pretrained_model = Speech2Text.from_pretrained(
        FINETUNE_MODEL,
        beam_size=10,
    )
    tokenizer = pretrained_model.tokenizer
    converter = pretrained_model.converter
    print("DEBUG: Tokenizer extracted successfully")

    # Clean up pretrained model from memory
    del pretrained_model
    print("DEBUG: Pretrained model removed from memory")

    def tokenize(text):
        """Convert text to token IDs using the model's tokenizer"""
        tokens = converter.tokens2ids(tokenizer.text2tokens(text))
        return np.array(tokens)

    def add_tokenized_fields(example):
        """Add tokenized fields to each example"""
        # Tokenize main text with language/task tokens
        text_tokens = tokenize(f"<eng><asr><notimestamps> {example['text']}")
        # Convert to list for dataset storage
        example['text_tokens'] = text_tokens.tolist()

        # Previous text (not applicable for LibriSpeech)
        text_prev_tokens = tokenize("<na>")
        # Convert to list for dataset storage
        example['text_prev_tokens'] = text_prev_tokens.tolist()

        # CTC text tokenization (same as raw text for LibriSpeech)
        text_ctc_tokens = tokenize(example['text'])
        # Convert to list for dataset storage
        example['text_ctc_tokens'] = text_ctc_tokens.tolist()

        return example

    # Load LibriSpeech dataset from disk
    print(f"DEBUG: Loading LibriSpeech dataset from {input_dataset_path}")
    dataset = load_from_disk(input_dataset_path)

    # Process each split
    tokenized_dataset = {}

    for split_name in dataset.keys():
        print(f"DEBUG: Processing {split_name} split...")

        # Cast audio to 16kHz and add tokenized fields
        split_data = dataset[split_name].cast_column(
            "audio", Audio(sampling_rate=16000))

        # Add tokenized fields with progress bar
        tokenized_split = split_data.map(
            add_tokenized_fields,
            desc=f"Tokenizing {split_name}",
        )

        tokenized_dataset[split_name] = tokenized_split
        print(
            f"DEBUG: Completed tokenization for {split_name} ({len(tokenized_split)} samples)")

    # Save the tokenized dataset
    print(f"DEBUG: Saving tokenized dataset to {output_dataset_path}")
    from datasets import DatasetDict
    final_dataset = DatasetDict(tokenized_dataset)
    final_dataset.save_to_disk(output_dataset_path)

    print("DEBUG: Pre-tokenization completed successfully!")
    print(f"DEBUG: Tokenized dataset saved to: {output_dataset_path}")

    # Print sample to verify
    sample = final_dataset["train"][0]
    print(f"DEBUG: Sample verification:")
    print(f"  Original text: {sample['text']}")
    print(f"  Text tokens shape: {sample['text_tokens'].shape}")
    print(f"  Text prev tokens shape: {sample['text_prev_tokens'].shape}")
    print(f"  Text CTC tokens shape: {sample['text_ctc_tokens'].shape}")


if __name__ == "__main__":
    main()
