from pathlib import Path
import argparse
import sys


# =========================
# 0. Make project root importable
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Optional LoRA SFT training script for HelloAgents."
    )

    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Base model name or local model path.",
    )

    parser.add_argument(
        "--dataset_file",
        type=str,
        default="workspace/training/sft/sft_text.jsonl",
        help="SFT text JSONL file with a 'text' field.",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="workspace/models/sft_lora",
        help="Output directory for LoRA adapters.",
    )

    parser.add_argument(
        "--num_train_epochs",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--learning_rate",
        type=float,
        default=2e-5,
    )

    parser.add_argument(
        "--max_length",
        type=int,
        default=1024,
    )

    parser.add_argument(
        "--lora_r",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--lora_dropout",
        type=float,
        default=0.05,
    )

    parser.add_argument(
        "--max_steps",
        type=int,
        default=5,
        help="Maximum training steps. Use a small value for smoke test.",
    )

    parser.add_argument(
        "--use_cpu",
        action="store_true",
        help="Force CPU training. This is slow but useful for smoke tests.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    dataset_path = Path(args.dataset_file)

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset file does not exist: {dataset_path}\n"
            "Please run: python scripts/build_sft_dataset.py"
        )

    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import SFTConfig, SFTTrainer
    except ImportError as e:
        raise ImportError(
            "Missing training dependencies.\n\n"
            "Install them first, for example:\n"
            "pip install torch transformers datasets peft trl accelerate\n\n"
            f"Original error: {e}"
        )

    print("=" * 80)
    print("Loading dataset")
    print("=" * 80)

    dataset = load_dataset(
        "json",
        data_files=str(dataset_path),
        split="train",
    )

    print(dataset)

    print("=" * 80)
    print("Loading model and tokenizer")
    print("=" * 80)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        trust_remote_code=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if torch.cuda.is_available() and not args.use_cpu:
        torch_dtype = torch.bfloat16
        device_map = "auto"
    else:
        torch_dtype = torch.float32
        device_map = None

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=True,
    )

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )

    training_args = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        logging_steps=1,
        save_steps=50,
        save_total_limit=2,
        dataset_text_field="text",
        max_length=args.max_length,
        packing=False,
        report_to="none",
    )

    print("=" * 80)
    print("Start SFT training")
    print("=" * 80)

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    trainer.train()

    print("=" * 80)
    print("Saving model")
    print("=" * 80)

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print(f"Done. Model saved to: {args.output_dir}")


if __name__ == "__main__":
    main()