"""
prepare_data.py — Tokenise source code into a flat uint16 binary for training.
-------------------------------------------------------------------------------
Uses tiktoken's cl100k_base encoding (the same tokenizer used by GPT-4 and
Codex) — it handles code significantly better than the gpt2 tokenizer because
it was trained on code-heavy data and tokenises identifiers, operators, and
indentation more efficiently.

Supports:
  - A directory of source files (recursively scanned by extension)
  - A single pre-merged .txt file
  - HuggingFace datasets (StarCoder, CodeSearchNet, etc.)

Usage
-----
  # From a directory of source files
  python prepare_data.py --input ./my_repos --output tokens.bin --mode dir

  # From a single merged text file
  python prepare_data.py --input mycode.txt --output tokens.bin --mode file

  # From HuggingFace StarCoder dataset
  python prepare_data.py --output tokens.bin --mode hf --hf_lang python --hf_limit 200000
"""

import os
import argparse
import numpy as np


# File extensions to include when scanning directories
CODE_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx",
    ".go", ".rs", ".cpp", ".c", ".h",
    ".java", ".kt", ".scala",
    ".rb", ".php", ".swift",
    ".sh", ".bash",
    ".sql",
    ".html", ".css",
    ".yaml", ".yml", ".toml", ".json",
    ".md",
}

FILE_SEPARATOR = "\n\n# ===== NEW FILE =====\n\n"


def get_tokenizer(encoding: str = "cl100k_base"):
    import tiktoken
    return tiktoken.get_encoding(encoding)


def collect_files(root: str, extensions: set) -> list:
    paths = []
    for dirpath, _, filenames in os.walk(root):
        if any(part.startswith(".") or part in {"node_modules", "__pycache__", ".git", "dist", "build", "venv"}
               for part in dirpath.split(os.sep)):
            continue
        for fname in filenames:
            if os.path.splitext(fname)[1].lower() in extensions:
                paths.append(os.path.join(dirpath, fname))
    return sorted(paths)


def prepare_from_directory(input_dir, output_path, encoding, max_file_kb):
    enc   = get_tokenizer(encoding)
    files = collect_files(input_dir, CODE_EXTENSIONS)

    if not files:
        print(f"No source files found in {input_dir}")
        return

    print(f"Found {len(files):,} source files in {input_dir}")

    all_tokens = []
    sep_tokens = enc.encode(FILE_SEPARATOR)
    skipped    = 0

    for i, path in enumerate(files):
        if os.path.getsize(path) > max_file_kb * 1024:
            skipped += 1
            continue
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        except Exception:
            skipped += 1
            continue

        if len(text.strip()) < 50 or text.count("\n") < 3:
            skipped += 1
            continue

        tokens = enc.encode_ordinary(text)
        all_tokens.extend(sep_tokens)
        all_tokens.extend(tokens)

        if (i + 1) % 500 == 0:
            print(f"  {i+1:,} / {len(files):,} files | {len(all_tokens):,} tokens so far")

    arr = np.array(all_tokens, dtype=np.uint16)
    arr.tofile(output_path)

    print(f"\nDone.")
    print(f"  Files processed : {len(files) - skipped:,}  (skipped {skipped:,})")
    print(f"  Total tokens    : {len(arr):,}  ({len(arr)/1e6:.1f}M)")
    print(f"  Output          : {output_path}")


def prepare_from_file(input_path, output_path, encoding):
    enc = get_tokenizer(encoding)
    print(f"Reading {input_path}...")
    with open(input_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    print(f"Tokenising {len(text):,} characters...")
    tokens = enc.encode_ordinary(text)
    arr    = np.array(tokens, dtype=np.uint16)
    arr.tofile(output_path)
    print(f"Saved {len(arr):,} tokens → {output_path}")


def prepare_from_huggingface(output_path, encoding, dataset="bigcode/starcoderdata", language="python", limit=200_000):
    """
    Download code from a HuggingFace dataset and tokenise it.

    Recommended datasets:
      bigcode/starcoderdata   — 80+ languages, best for code LLMs
      codeparrot/github-code  — GitHub code, filterable by language
      code_search_net         — Python/Java/JS/PHP/Go/Ruby with docstrings
    """
    from datasets import load_dataset

    enc = get_tokenizer(encoding)
    print(f"Downloading {dataset} (language={language}, limit={limit:,})...")
    ds = load_dataset(dataset, language, split="train", streaming=True, trust_remote_code=True)

    all_tokens = []
    sep_tokens = enc.encode(FILE_SEPARATOR)
    count      = 0

    for item in ds:
        text = item.get("content") or item.get("code") or item.get("text") or ""
        if len(text.strip()) < 50:
            continue
        tokens = enc.encode_ordinary(text)
        all_tokens.extend(sep_tokens)
        all_tokens.extend(tokens)
        count += 1
        if count % 10_000 == 0:
            print(f"  {count:,} / {limit:,} files | {len(all_tokens):,} tokens")
        if count >= limit:
            break

    arr = np.array(all_tokens, dtype=np.uint16)
    arr.tofile(output_path)
    print(f"\nDone. {count:,} files | {len(arr):,} tokens → {output_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode",        default="file",  choices=["file", "dir", "hf"])
    p.add_argument("--input",       default=None)
    p.add_argument("--output",      default="tokens.bin")
    p.add_argument("--encoding",    default="cl100k_base")
    p.add_argument("--max_file_kb", type=int, default=500)
    p.add_argument("--hf_dataset",  default="bigcode/starcoderdata")
    p.add_argument("--hf_lang",     default="python")
    p.add_argument("--hf_limit",    type=int, default=200_000)
    args = p.parse_args()

    if args.mode == "dir":
        assert args.input, "--input required for --mode dir"
        prepare_from_directory(args.input, args.output, args.encoding, args.max_file_kb)
    elif args.mode == "file":
        assert args.input, "--input required for --mode file"
        prepare_from_file(args.input, args.output, args.encoding)
    elif args.mode == "hf":
        prepare_from_huggingface(args.output, args.encoding, args.hf_dataset, args.hf_lang, args.hf_limit)