"""
generate.py — Code completion using a trained CodeLLM checkpoint.
------------------------------------------------------------------
Load a checkpoint and generate code from a prompt such as a
function signature, a partial class, or a comment describing
what the code should do.

Usage
-----
  # Complete a Python function
  python generate.py --ckpt runs/ckpt_0100000.pt \\
      --prompt "def binary_search(arr, target):"

  # Complete from a file (reads last N lines as context)
  python generate.py --ckpt runs/ckpt_0100000.pt --prompt_file myfile.py --context_lines 20

  # Interactive REPL mode
  python generate.py --ckpt runs/ckpt_0100000.pt --interactive
"""

import argparse
import torch
import tiktoken
from model import CodeLLM, ModelConfig


def load_model(ckpt_path: str, device: str):
    ckpt  = torch.load(ckpt_path, map_location=device)
    cfg   = ModelConfig(**ckpt["config"])
    model = CodeLLM(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"Loaded CodeLLM from {ckpt_path}")
    print(f"  Parameters : {model.num_parameters():,}")
    print(f"  Context    : {cfg.context_length} tokens")
    return model, cfg


def generate(model, enc, prompt: str, cfg, args, device: str) -> str:
    ids       = enc.encode(prompt)
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)

    # Warn if prompt is very long
    if len(ids) > cfg.context_length - 64:
        print(f"Warning: prompt is {len(ids)} tokens — close to context limit ({cfg.context_length}). Truncating.")
        input_ids = input_ids[:, -(cfg.context_length - 64):]

    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )

    # Decode only the newly generated tokens (not the prompt)
    new_ids     = output_ids[0][len(ids):].tolist()
    completion  = enc.decode(new_ids)
    return completion


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt",           required=True,   help="Path to checkpoint .pt file")
    p.add_argument("--prompt",         default=None,    help="Code prompt / function signature to complete")
    p.add_argument("--prompt_file",    default=None,    help="Read prompt from a source file")
    p.add_argument("--context_lines",  type=int, default=30,
                   help="When using --prompt_file, use the last N lines as context")
    p.add_argument("--interactive",    action="store_true",
                   help="Run an interactive REPL for code completion")
    p.add_argument("--max_new_tokens", type=int,   default=256)
    p.add_argument("--temperature",    type=float, default=0.4,
                   help="Lower = more deterministic code. Higher = more creative.")
    p.add_argument("--top_k",          type=int,   default=40)
    p.add_argument("--top_p",          type=float, default=0.92)
    p.add_argument("--show_prompt",    action="store_true",
                   help="Print the prompt before the completion")
    args = p.parse_args()

    device = "mps" if torch.backends.mps.is_available() else \
             "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    model, cfg = load_model(args.ckpt, device)
    enc        = tiktoken.get_encoding("cl100k_base")

    # ── Interactive REPL ─────────────────────────────────────────────────────
    if args.interactive:
        print("\nCodeLLM Interactive Mode")
        print("Type your code prompt and press Enter twice to generate.")
        print("Type 'quit' to exit.\n")
        while True:
            print(">>> ", end="", flush=True)
            lines = []
            try:
                while True:
                    line = input()
                    if line.lower() == "quit":
                        return
                    if line == "" and lines and lines[-1] == "":
                        break
                    lines.append(line)
            except (EOFError, KeyboardInterrupt):
                return

            prompt     = "\n".join(lines).strip()
            completion = generate(model, enc, prompt, cfg, args, device)
            print("\n" + "─" * 60)
            if args.show_prompt:
                print(prompt, end="")
            print(completion)
            print("─" * 60 + "\n")
        return

    # ── Single prompt from file ───────────────────────────────────────────────
    if args.prompt_file:
        with open(args.prompt_file, "r", encoding="utf-8") as f:
            file_lines = f.readlines()
        prompt = "".join(file_lines[-args.context_lines:])
    elif args.prompt:
        prompt = args.prompt
    else:
        print("Error: provide --prompt, --prompt_file, or --interactive")
        return

    completion = generate(model, enc, prompt, cfg, args, device)

    print("\n" + "=" * 60)
    if args.show_prompt:
        print(prompt, end="")
    print(completion)
    print("=" * 60)


if __name__ == "__main__":
    main()