import argparse
import os
import pathlib
import sys

os.environ.setdefault("DIFFSYNTH_ATTENTION_IMPLEMENTATION", "torch")
if os.environ.get("SIGNVIP_DIT_DISABLE_XFORMERS", "true").lower() == "true":
    sys.modules["xformers"] = None

import torch

from diffsynth.pipelines.wan_video import (
    ModelConfig,
    WanVideoPipeline,
    WanVideoUnit_PromptEmbedder,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text_encoder", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    output_path = pathlib.Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=torch.device(args.device),
        model_configs=[ModelConfig(path=args.text_encoder)],
        tokenizer_config=ModelConfig(path=args.tokenizer),
        audio_processor_config=None,
        redirect_common_files=False,
    )
    if pipe.text_encoder is None or pipe.tokenizer is None:
        raise RuntimeError("Failed to load the WAN text encoder or tokenizer.")

    pipe.text_encoder.eval()
    with torch.no_grad():
        context = WanVideoUnit_PromptEmbedder().encode_prompt(pipe, "")
    context = context.detach().to(device="cpu", dtype=torch.bfloat16)
    if tuple(context.shape) != (1, 512, 4096):
        raise RuntimeError(f"Unexpected WAN empty context shape: {tuple(context.shape)}")
    if not torch.isfinite(context.float()).all():
        raise RuntimeError("WAN empty context contains non-finite values.")

    torch.save(context, output_path)
    print(
        f"Saved WAN empty context {tuple(context.shape)} "
        f"({context.dtype}) to {output_path}"
    )


if __name__ == "__main__":
    main()
