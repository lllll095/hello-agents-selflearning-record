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
        description="Run inference with a base model and an optional LoRA adapter."
    )

    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Base model name or local model path.",
    )

    parser.add_argument(
        "--adapter_dir",
        type=str,
        default="workspace/models/sft_lora_smoke",
        help="Path to trained LoRA adapter directory.",
    )

    parser.add_argument(
        "--prompt",
        type=str,
        default="请通过 MCP 调用 calculator，计算 12 * 8，并解释过程。",
        help="User prompt for inference.",
    )

    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=300,
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
    )

    parser.add_argument(
        "--compare_base",
        action="store_true",
        help="If set, compare base model output and LoRA-adapted model output.",
    )

    parser.add_argument(
        "--use_cpu",
        action="store_true",
        help="Force CPU inference.",
    )

    parser.add_argument(
        "--output_path",
        type=str,
        default="workspace/training/sft/inference_report.md",
        help="Where to save the inference report.",
    )

    return parser.parse_args()


DEFAULT_SYSTEM_PROMPT = """
你是一个会使用工具的 ReAct Agent。

你需要根据用户任务，决定是否调用工具，并按照以下格式输出：

Thought: 说明你下一步要做什么。
Action: 工具名。
Action Input: 工具输入。
Observation: 工具返回结果。

当你已经可以回答用户时，输出：

Final Answer: 最终答案。

要求：
- 工具调用要合理。
- 不要编造 Observation。
- 最终回答要清楚、结构化、适合学习。
""".strip()


def build_training_style_prompt(user_prompt: str) -> str:
    """
    Build a prompt consistent with our exported SFT text format.

    In sft.py, we exported data in this style:

        <|system|>
        ...
        <|user|>
        ...
        <|assistant|>
        ...

    So inference should use the same format.
    """
    return (
        f"<|system|>\n{DEFAULT_SYSTEM_PROMPT}\n\n"
        f"<|user|>\n{user_prompt}\n\n"
        f"<|assistant|>\n"
    )


def get_device(use_cpu: bool):
    import torch

    if torch.cuda.is_available() and not use_cpu:
        return "cuda"

    return "cpu"


def load_base_model(model_name: str, use_cpu: bool):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = get_device(use_cpu)

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if device == "cuda":
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            trust_remote_code=True,
        )
        model.to(device)

    model.eval()

    return model, tokenizer, device


def load_lora_model(model_name: str, adapter_dir: str, use_cpu: bool):
    from peft import PeftModel

    base_model, tokenizer, device = load_base_model(
        model_name=model_name,
        use_cpu=use_cpu,
    )

    adapter_path = Path(adapter_dir)

    if not adapter_path.exists():
        raise FileNotFoundError(
            f"LoRA adapter directory does not exist: {adapter_path}"
        )

    model = PeftModel.from_pretrained(
        base_model,
        str(adapter_path),
    )

    model.eval()

    return model, tokenizer, device


def generate_text(
    model,
    tokenizer,
    device: str,
    input_text: str,
    max_new_tokens: int,
    temperature: float,
):
    import torch

    inputs = tokenizer(
        input_text,
        return_tensors="pt",
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    do_sample = temperature > 0.0

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            top_p=0.9 if do_sample else None,
            pad_token_id=tokenizer.eos_token_id,
        )

    prompt_length = inputs["input_ids"].shape[-1]
    new_tokens = output_ids[0][prompt_length:]

    generated_text = tokenizer.decode(
        new_tokens,
        skip_special_tokens=True,
    )

    return generated_text.strip()


def main():
    args = parse_args()

    prompt_text = build_training_style_prompt(args.prompt)

    report_lines = []

    report_lines.append("# SFT LoRA Inference Report")
    report_lines.append("")
    report_lines.append(f"- model_name: `{args.model_name}`")
    report_lines.append(f"- adapter_dir: `{args.adapter_dir}`")
    report_lines.append(f"- prompt: {args.prompt}")
    report_lines.append(f"- max_new_tokens: {args.max_new_tokens}")
    report_lines.append(f"- temperature: {args.temperature}")
    report_lines.append("")

    if args.compare_base:
        print("=" * 80)
        print("Generating with base model")
        print("=" * 80)

        base_model, base_tokenizer, base_device = load_base_model(
            model_name=args.model_name,
            use_cpu=args.use_cpu,
        )

        base_output = generate_text(
            model=base_model,
            tokenizer=base_tokenizer,
            device=base_device,
            input_text=prompt_text,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )

        report_lines.append("## Base Model Output")
        report_lines.append("")
        report_lines.append("```text")
        report_lines.append(base_output)
        report_lines.append("```")
        report_lines.append("")

        # Free memory before loading LoRA model.
        del base_model

        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    print("=" * 80)
    print("Generating with LoRA-adapted model")
    print("=" * 80)

    lora_model, lora_tokenizer, lora_device = load_lora_model(
        model_name=args.model_name,
        adapter_dir=args.adapter_dir,
        use_cpu=args.use_cpu,
    )

    lora_output = generate_text(
        model=lora_model,
        tokenizer=lora_tokenizer,
        device=lora_device,
        input_text=prompt_text,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )

    report_lines.append("## LoRA Model Output")
    report_lines.append("")
    report_lines.append("```text")
    report_lines.append(lora_output)
    report_lines.append("```")
    report_lines.append("")

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    print("\n" + "=" * 80)
    print("Prompt")
    print("=" * 80)
    print(args.prompt)

    if args.compare_base:
        print("\n" + "=" * 80)
        print("Base Model Output")
        print("=" * 80)
        print(base_output)

    print("\n" + "=" * 80)
    print("LoRA Model Output")
    print("=" * 80)
    print(lora_output)

    print("\n" + "=" * 80)
    print("Saved report")
    print("=" * 80)
    print(output_path)


if __name__ == "__main__":
    main()