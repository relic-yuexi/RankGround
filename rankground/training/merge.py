"""Merge a trained LoRA adapter into a standalone reranker checkpoint."""

from pathlib import Path
from rankground.arguments import ArgumentParser


def main():
    parser = ArgumentParser(prog="rankground merge", description=__doc__)
    parser.add_argument(
        "--base_model",
        default="Qwen/Qwen3-VL-Reranker-2B",
        help="Base reranker checkpoint path or Hugging Face ID used for training",
    )
    parser.add_argument(
        "--lora_path",
        required=True,
        help="Directory containing the trained LoRA adapter checkpoint",
    )
    parser.add_argument(
        "--output_path",
        required=True,
        help="New destination directory for the merged standalone checkpoint",
    )
    args = parser.parse_args()
    if Path(args.output_path).exists():
        parser.error("--output_path must be a new directory")

    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, device_map="cpu"
    )
    model = PeftModel.from_pretrained(model, args.lora_path).merge_and_unload()
    processor = AutoProcessor.from_pretrained(args.lora_path)
    model.save_pretrained(args.output_path)
    processor.save_pretrained(args.output_path)


if __name__ == "__main__":
    main()
