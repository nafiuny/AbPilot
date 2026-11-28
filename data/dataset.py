# dataset.py
import logging
import torch
import json
from torch.utils.data import DataLoader
from transformers import BertTokenizer, AutoTokenizer
from datasets import Dataset, DatasetDict

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)
log = logger


def spaced(seq):
    return " ".join(list(seq))


def helper_fn_infilling(src_ids, cdr):
    infill_loc_indices = []
    infill_mask = torch.zeros_like(src_ids).bool()

    for i, cdr_batch in enumerate(cdr):
        loc_list = []
        for j, charac in enumerate(cdr_batch):
            if charac == "T":
                loc_list.append(j + 1)
                infill_mask[i, j + 1] = True
        infill_loc_indices.append(loc_list)

    max_len = max(len(ele) for ele in infill_loc_indices)
    for idx, ele in enumerate(infill_loc_indices):
        ele = ele + [-1] * (max_len - len(ele))
        infill_loc_indices[idx] = torch.LongTensor(ele)

    return torch.stack(infill_loc_indices), infill_mask


def format_paired_sequence(heavy_seq, light_seq):
    heavy_spaced = ' '.join(heavy_seq)
    light_spaced = ' '.join(light_seq)
    return f"{heavy_spaced} [SEP] {light_spaced}"

def batch_infilling_collate_v24(batch, ab_tokenizer, ag_tokenizer, max_len=512):
    key, antibody_seq, antibody_cdr, antigen_seq = [], [], [], []
    paired_sequences, epitope_mask = [], []

    for sample in batch:
        key.append(sample["Key"])

        heavy_seq = sample["heavy_chain_seq"]
        light_seq = sample["light_chain_seq"]

        paired = format_paired_sequence(heavy_seq, light_seq)
        paired_sequences.append(paired)

        antibody_cdr.append(sample["antibody_cdr"])

        antigen_seq.append(spaced(sample["antigen_seq"][:max_len - 2]))
        epitope_mask.append(sample["epitope_mask"][:max_len - 2])

    # Tokenization
    antibody_tokens = ab_tokenizer(
        paired_sequences,
        add_special_tokens=True,
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt"
    )

    antigen_tokens = ag_tokenizer(
        antigen_seq,
        add_special_tokens=True,
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt"
    )

    # Antibody infilling setup
    src_ids = antibody_tokens["input_ids"].clone()
    src_mask_padding = antibody_tokens["attention_mask"]
    tgt_ids = src_ids.clone()
    tgt_mask_padding = src_mask_padding.clone()

    infill_loc_indices, infill_mask = helper_fn_infilling(
        src_ids, antibody_cdr
    )

    L_ag = antigen_tokens["input_ids"].shape[1]
    epitope_tensor = torch.zeros(len(batch), L_ag).bool()

    for i, mask in enumerate(epitope_mask):
        for j, v in enumerate(mask):
            if v == "1" and j + 1 < L_ag:
                epitope_tensor[i, j + 1] = True

    # Apply masking
    for i in range(len(src_ids)):
        for j in infill_loc_indices[i]:
            if j != -1:
                src_ids[i, j] = ab_tokenizer.mask_token_id

    return {
        "key": key,
        "src_ids": src_ids,
        "src_mask_padding": src_mask_padding,
        "tgt_ids": tgt_ids,
        "tgt_mask_padding": tgt_mask_padding,
        "infill_loc_indices": infill_loc_indices,
        "infill_mask": infill_mask,
        "antigen_ids": antigen_tokens["input_ids"],
        "antigen_mask": antigen_tokens["attention_mask"],
        "epitope_mask": epitope_tensor,
        "antigen_seq": antigen_seq,
    }




def create_dataset_manual_v24(dataset_name):
    if dataset_name != "sabdab":
        raise Exception(f"Dataset for {dataset_name} not defined.")
    
    data_root = "data/sabdab"
    splits = {"train": f"{data_root}/sabdab_prepared_train_clean.jsonl",
              "validation": f"{data_root}/sabdab_prepared_val_clean.jsonl",
              "test": f"{data_root}/sabdab_prepared_test.jsonl"}  
              
    data_dict = {}
    for split, filename in splits.items():
        examples = []
        with open(filename, "r") as f:
            for line in f:
                obj = json.loads(line)
                examples.append({
                    "Key": obj["pdb"],
                    "heavy_chain_seq": obj["heavy_chain_seq"],
                    "light_chain_seq": obj["light_chain_seq"],
                    "antibody_cdr": obj["heavy_cdr_mask"].replace("3", "T"),
                    "antigen_seq": obj["antigen_seq"],
                    "epitope_mask": obj["epitop_mask"],
                })
        data_dict[split] = Dataset.from_list(examples)

    ds = DatasetDict(data_dict)
    return ds


def create_dataloader(dataset_name, ab_tokenizer_name, ag_tokenizer_name, cache, bsize, bsize_eval, num_workers):

    ab_tokenizer = BertTokenizer.from_pretrained(
        ab_tokenizer_name,
        do_lower_case=False,
        local_files_only=True
    )

    ag_tokenizer = AutoTokenizer.from_pretrained(
        ag_tokenizer_name,
        local_files_only=True
    )

    ds = create_dataset_manual_v24(dataset_name)

    collator_fn = lambda batch: batch_infilling_collate_v24(
        batch,
        ab_tokenizer,
        ag_tokenizer
    )

    train_dl = DataLoader(
        ds["train"],
        batch_size=bsize,
        shuffle=True,
        collate_fn=collator_fn,
        num_workers=num_workers,
        drop_last=True
    )

    dev_dl = DataLoader(
        ds["validation"],
        batch_size=bsize_eval,
        shuffle=False,
        collate_fn=collator_fn,
        num_workers=num_workers
    )

    test_dl = DataLoader(
        ds["test"],
        batch_size=bsize_eval,
        shuffle=False,
        collate_fn=collator_fn,
        num_workers=num_workers
    )

    log.info(f"train batches = {len(train_dl)} of [{len(ds['train'])}] samples")
    log.info(f"validation batches = {len(dev_dl)} of [{len(ds['validation'])}] samples")
    log.info(f"test batches = {len(test_dl)} of [{len(ds['test'])}] samples")
    log.info(f"tokenizer = {ab_tokenizer}")

    return {
        "train": train_dl,
        "validation": dev_dl,
        "test": test_dl,
        "ab_tokenizer": ab_tokenizer,
        "ag_tokenizer": ag_tokenizer,
    }