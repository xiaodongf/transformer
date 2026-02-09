# saved as transformer/data/openwebtext/prepare.py
import os
from tqdm import tqdm
import numpy as np
import tiktoken
from datasets import load_dataset 

num_proc = 8
num_proc_load = 8

# Use the large disk space on /data
DATA_CACHE_DIR = "/data/transformer_data/cache"
OUTPUT_DIR = "/data/transformer_data"

if __name__ == '__main__':
    # Ensure directories exist
    os.makedirs(DATA_CACHE_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Downloading full OpenWebText to {DATA_CACHE_DIR}...")
    # Load the full dataset, using the cache dir on the large disk
    dataset = load_dataset("openwebtext", num_proc=num_proc_load, cache_dir=DATA_CACHE_DIR)

    split_dataset = dataset["train"].train_test_split(test_size=0.0005, seed=2357, shuffle=True)
    split_dataset['val'] = split_dataset.pop('test') 

    enc = tiktoken.get_encoding("gpt2")
    def process(example):
        ids = enc.encode_ordinary(example['text']) 
        ids.append(enc.eot_token) 
        out = {'ids': ids, 'len': len(ids)}
        return out

    tokenized = split_dataset.map(
        process,
        remove_columns=['text'],
        desc="tokenizing the splits",
        num_proc=num_proc,
    )

    for split, dset in tokenized.items():
        arr_len = np.sum(dset['len'], dtype=np.uint64)
        # Save .bin files to the large disk location
        filename = os.path.join(OUTPUT_DIR, f'{split}.bin')
        
        if os.path.exists(filename):
            print(f"{filename} already exists, skipping write...")
            continue

        dtype = np.uint16 
        arr = np.memmap(filename, dtype=dtype, mode='w+', shape=(arr_len,))
        total_batches = 1024

        idx = 0
        for batch_idx in tqdm(range(total_batches), desc=f'writing {filename}'):
            batch = dset.shard(num_shards=total_batches, index=batch_idx, contiguous=True).with_format('numpy')
            arr_batch = np.concatenate(batch['ids'])
            arr[idx : idx + len(arr_batch)] = arr_batch
            idx += len(arr_batch)
        arr.flush()
