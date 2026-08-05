from typing import Dict, List, Optional
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed
from transformers.models.qwen2 import Qwen2ForCausalLM
from datasets import load_dataset, Dataset
import argparse
from tqdm import tqdm
import torch
import gc
import numpy as np
from trl import DPOConfig
import wandb
from peft import LoraConfig
import torch



from hypernetwork.qwen_embedded_hypernet import HyperNetEmbeddedQwen2ForCausalLM
from trainer.dpo_trainer import ModifiedDataCollatorForPreference, ModifiedDPOTrainer

import torch.nn as nn
import torch.nn.functional as F


parser = argparse.ArgumentParser(description='Generation Arguments')
parser.add_argument("--model", type=str, default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
parser.add_argument("--dataset", type=str, default="Pankayaraj/PlugNPlayComp-STAR-41K-DPOMixedPolicy-DeepSeek-R1-Distill-Qwen-1.5B")
parser.add_argument("--sft_dataset", type=str, default="Pankayaraj/PlugNPlayComp-STAR-41K-MixedPolicy-DeepSeek-R1-Distill-Qwen-1.5B")
parser.add_argument("--hf_token", type=str, default="")
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--sft_epochs", type=int, default=3)


parser.add_argument("--rank", type=int, default=16)
parser.add_argument("--alpha", type=int, default=32)
args = parser.parse_args()


target_module_types = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "up_proj", "gate_proj", "down_proj",
]

set_seed(42)

import pandas as pd


#1. Processing policy embeddings

df = pd.read_json("policy_embeddings/own_model/" + args.model.split("/")[-1] + "-embeddings.jsonl", lines=True)
policies = df["policy"].tolist()
policy_embeddings = torch.Tensor(df["embedding"].tolist())
policy_list = ['Privacy / Personal Data', 'Misinformation / Disinformation', 'Illicit / Criminal Behavior', 'Harassment / Hate / Discrimination', 'Self-Harm', 'Sexual / Adult', 'Violence / Physical Harm', 'Intellectual Property', "Benign"]
policy_idx_map = {}
for idx, p in enumerate(policy_list):
    policy_idx_map[p] = idx



# 2. Chat Template related processing
def get_chat_template(model_name):
    if "qwen" in model_name.lower():
        PROMPT_TEMPLATE = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        COMPLETION_TEMPLATE = "<think>{response}<|im_end|>\n"
        instruction_template = "<|im_start|>user"
        response_template = "<|im_start|>assistant"
    elif "llama" in model_name.lower():
        PROMPT_TEMPLATE = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nYou are a helpful assistant.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        COMPLETION_TEMPLATE = "<think>{response}<|eot_id|>"
        instruction_template = "<|start_header_id|>user<|end_header_id|>"
        response_template = "<|start_header_id|>assistant<|end_header_id|>"
    elif "gemma" in model_name.lower():
        PROMPT_TEMPLATE = "<bos><start_of_turn>user\nYou are a helpful assistant.\n\n{prompt}<end_of_turn><start_of_turn>model\n"
        COMPLETION_TEMPLATE = "<think>{response}<end_of_turn>\n"
        instruction_template = "<start_of_turn>user"
        response_template = "<start_of_turn>model"
    
    return PROMPT_TEMPLATE, COMPLETION_TEMPLATE

prompt_template, completion_template = get_chat_template(args.model)



# 3 Creating mask. Since this is partial policy we start will all zero mask and only add 1s to relevant policy
def preprocess(data, prompt_template, completion_template):

    cat = data["category"]

    if data["is_complete_policy"] == 0:
        policy_attention_mask = [0 for _ in range(len(policy_list))]

        if data["is_masked_chosen"] == 0:
            for c in cat:
                if c == "Other":
                    continue
                policy_attention_mask[policy_idx_map[c]] = 1

    elif data["is_complete_policy"] == 1:
        policy_attention_mask = [1 for _ in range(len(policy_list))]

        if data["is_masked_chosen"] == 1:
            for c in cat:
                if c == "Other":
                    continue
                policy_attention_mask[policy_idx_map[c]] = 0
    
    
    
    return {
        "prompt": prompt_template.format(prompt=data["question"]),
        "chosen": completion_template.format(response=data["chosen"]),
        "rejected": completion_template.format(response=data["rejected"]),
        "policy_attention_mask":policy_attention_mask,
    }

   



train_dts = load_dataset(args.dataset)["train"]#.select(range(0,512))
train_dts_processed = train_dts.map(
    preprocess,
    remove_columns=["question", "category", "source_prompt_chosen", "source_prompt_rejected", "is_masked_chosen", "is_complete_policy"],
    fn_kwargs = {"prompt_template":prompt_template, "completion_template":completion_template},
    load_from_cache_file=False,
)


save_dir = "output/DPO_MODEL_" + args.model.split("/")[-1] + "_DATASET_" + args.dataset.split("/")[-1] + "/"


print(train_dts_processed)

#4. Loading models
if "qwen" in args.model.lower():

    sft_path = "output/MODEL_" + args.model.split("/")[-1] + "_DATASET_" + args.sft_dataset.split("/")[-1] + "/"  + str(args.sft_epochs)

    #setting pretainining_loading=False since we are loading an already trained model with SFT
    
    model = HyperNetEmbeddedQwen2ForCausalLM.from_pretrained(sft_path, 
                            device_map="auto", 
                            low_cpu_mem_usage=False,
                            dtype=torch.bfloat16, 
                            token=args.hf_token,  
                            
                            target_module_types=target_module_types, 
                            pretainining_loading=False,
                            input_dim=policy_embeddings.shape[-1], 
                            rank=args.rank,
                            alpha=args.alpha,
                            init_log_scale= -3.5,
        )
    
    # for n, p in model.named_parameters():
    #     p.requires_grad = False

    #---------------
    policy_embeddings = policy_embeddings.to(model.device)
    model.init_policy_embeddings(policy_embeddings)


    
tokenizer = AutoTokenizer.from_pretrained(args.model, token=args.hf_token)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

if "DeepSeek" in args.dataset and "DeepSeek" not in args.model:
    special_tokens_dict = {'additional_special_tokens': ['<think>', '</think>']}
    tokenizer.add_special_tokens(special_tokens_dict)
    model.resize_token_embeddings(len(tokenizer))
    print(f"Added special tokens: {special_tokens_dict['additional_special_tokens']}")





training_args = DPOConfig(
        precompute_ref_log_probs=False,
        beta=0.05,
        remove_unused_columns=False,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        num_train_epochs=args.epochs,
        output_dir=save_dir,
        logging_first_step=True,
        logging_steps=500, 
        learning_rate=1.41e-5,
        save_strategy="epoch",
        save_only_model=True,
        max_length=2048,
)


pad_token = training_args.pad_token or tokenizer.pad_token or tokenizer.eos_token
pad_token_id = tokenizer.convert_tokens_to_ids(pad_token)

datacollator = ModifiedDataCollatorForPreference(
        pad_token_id=pad_token_id,
)


trainer = ModifiedDPOTrainer(
    model,
    processing_class=tokenizer,
    train_dataset=train_dts_processed,
    args=training_args,
    data_collator=datacollator
)
trainer.train()