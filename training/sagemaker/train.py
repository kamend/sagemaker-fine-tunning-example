import argparse
import gc
import json
import os
import shutil

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import DataCollatorForCompletionOnlyLM, SFTTrainer


def parse_args():
    parser = argparse.ArgumentParser()

    # Hyperparameters
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--max_seq_length", type=int, default=1024)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)

    # SageMaker environment
    parser.add_argument("--model_dir", type=str, default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    parser.add_argument("--train_dir", type=str, default=os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
    parser.add_argument("--validation_dir", type=str, default=os.environ.get("SM_CHANNEL_VALIDATION", "/opt/ml/input/data/validation"))

    return parser.parse_args()


def format_chat(example, tokenizer):
    """Format messages using the tokenizer's chat template."""
    text = tokenizer.apply_chat_template(
        example["messages"], tokenize=False, add_generation_prompt=False
    )
    return {"text": text}


def load_data(train_dir, validation_dir, tokenizer):
    """Load and format JSONL datasets."""
    train_files = [os.path.join(train_dir, f) for f in os.listdir(train_dir) if f.endswith(".jsonl")]
    valid_files = [os.path.join(validation_dir, f) for f in os.listdir(validation_dir) if f.endswith(".jsonl")]

    train_dataset = load_dataset("json", data_files=train_files, split="train")
    valid_dataset = load_dataset("json", data_files=valid_files, split="train")

    train_dataset = train_dataset.map(lambda x: format_chat(x, tokenizer), remove_columns=train_dataset.column_names)
    valid_dataset = valid_dataset.map(lambda x: format_chat(x, tokenizer), remove_columns=valid_dataset.column_names)

    print(f"Training samples: {len(train_dataset)}, Validation samples: {len(valid_dataset)}")
    print(f"Sample text:\n{train_dataset[0]['text'][:500]}")

    return train_dataset, valid_dataset


def create_qlora_model(args):
    """Load base model with QLoRA quantization and apply LoRA adapter."""
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )

    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, tokenizer


def merge_and_save(args, tokenizer):
    """Merge LoRA adapter with base model in fp16 and save."""
    adapter_path = "/tmp/lora_adapter"

    print("Reloading base model in fp16 for merging...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    print("Loading LoRA adapter onto fp16 model...")
    model = PeftModel.from_pretrained(base_model, adapter_path)

    print("Merging adapter weights...")
    model = model.merge_and_unload()

    print(f"Saving merged model to {args.model_dir}")
    model.save_pretrained(args.model_dir)
    tokenizer.save_pretrained(args.model_dir)

    # Copy inference code into model directory
    code_dir = os.path.join(args.model_dir, "code")
    os.makedirs(code_dir, exist_ok=True)

    scripts_dir = os.path.dirname(os.path.abspath(__file__))
    shutil.copy(os.path.join(scripts_dir, "inference.py"), code_dir)

    # Create minimal requirements.txt for inference
    with open(os.path.join(code_dir, "requirements.txt"), "w") as f:
        f.write("accelerate==1.2.1\n")

    # Verify clean output structure
    print("\nModel output structure:")
    for root, dirs, files in os.walk(args.model_dir):
        level = root.replace(args.model_dir, "").count(os.sep)
        indent = "  " * level
        print(f"{indent}{os.path.basename(root)}/")
        for f in files:
            print(f"{indent}  {f}")

    # Sanity check: config.json must be at root, not nested
    assert os.path.exists(os.path.join(args.model_dir, "config.json")), \
        "config.json not found at model root — model structure is wrong!"
    assert os.path.exists(os.path.join(args.model_dir, "code", "inference.py")), \
        "code/inference.py not found — inference handler missing!"

    print("\nModel saved with correct structure.")


def train(args):
    model, tokenizer = create_qlora_model(args)
    train_dataset, valid_dataset = load_data(args.train_dir, args.validation_dir, tokenizer)

    training_args = TrainingArguments(
        output_dir="/opt/ml/checkpoints",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        bf16=True,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="none",
    )

    # Only compute loss on assistant response tokens, not the prompt
    response_template = "<|im_start|>assistant\n"
    collator = DataCollatorForCompletionOnlyLM(
        response_template=response_template,
        tokenizer=tokenizer,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        tokenizer=tokenizer,
        data_collator=collator,
        max_seq_length=args.max_seq_length,
        dataset_text_field="text",
        packing=False,
    )

    print("Starting training...")
    trainer.train()

    # Save LoRA adapter temporarily
    adapter_path = "/tmp/lora_adapter"
    trainer.model.save_pretrained(adapter_path)
    print(f"LoRA adapter saved to {adapter_path}")

    # Free QLoRA model memory before merge
    del model
    del trainer
    torch.cuda.empty_cache()
    gc.collect()

    merge_and_save(args, tokenizer)


if __name__ == "__main__":
    args = parse_args()
    train(args)
