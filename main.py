from modelscope import snapshot_download, AutoTokenizer
from transformers import AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForSeq2Seq
from transformers import TrainingArguments, Trainer
import torch

# 在modelscope上下载Qwen模型到本地目录下
model_dir = snapshot_download("Qwen/Qwen3-0.6B", cache_dir="./", revision="master")

# Transformers加载模型权重
tokenizer = AutoTokenizer.from_pretrained("./Qwen/Qwen3-0.6B", use_fast=False, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained("./Qwen/Qwen3-0.6B", device_map="auto", torch_dtype=torch.bfloat16)

args = TrainingArguments(
    ...,
    report_to="swanlab",
    run_name="qwen3-0.6B",
)

trainer = Trainer(..., args=args)