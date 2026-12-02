import os
import json
import struct
import torch
import numpy as np
from safetensors import safe_open
from huggingface_hub import snapshot_download

MAGIC = 0x51495845
VERSION = 4
BLOCK_SIZE = 32

TYPE_FP32 = 0
TYPE_FP16 = 1
TYPE_Q4_EXIS = 5

def quantize_w4_block32(weights_f32: torch.Tensor):
    n_elements = weights_f32.numel()
    if n_elements % BLOCK_SIZE != 0:
        raise ValueError(f"tensor with {n_elements} elements is not divisible by {BLOCK_SIZE}")
    n_blocks = n_elements // BLOCK_SIZE
    blocks = weights_f32.view(n_blocks, BLOCK_SIZE)

    abs_blocks = torch.abs(blocks)
    max_vals = torch.max(abs_blocks, dim=1).values
    scales = torch.where(max_vals != 0, max_vals / 7.0, torch.ones_like(max_vals))

    q = torch.clamp(torch.round(blocks / scales.unsqueeze(1)), -8, 7).to(torch.int32)
    q_unsigned = (q + 8).to(torch.uint8)

    q_low = q_unsigned[:, 0::2]
    q_high = q_unsigned[:, 1::2]
    packed_weights = (q_low & 0x0F) | ((q_high & 0x0F) << 4)

    scales_bytes = scales.to(torch.float16).numpy().tobytes()
    weights_bytes = packed_weights.numpy().tobytes()

    return scales_bytes + weights_bytes

ALIGN = 128

def collect_eos_ids(model_dir, config):
    ids = []

    def add(v):
        if v is None:
            return
        for x in (v if isinstance(v, list) else [v]):
            if int(x) not in ids:
                ids.append(int(x))

    add(config.get("eos_token_id"))
    gp = os.path.join(model_dir, "generation_config.json")
    if os.path.exists(gp):
        with open(gp, "r", encoding="utf-8") as f:
            add(json.load(f).get("eos_token_id"))
    return ids

def convert_hf_model_to_exiq_v4(model_id_or_path: str, output_file: str):
    if not os.path.exists(model_id_or_path):
        print(f"load {model_id_or_path} Hugging Face...")
        model_dir = snapshot_download(repo_id=model_id_or_path, allow_patterns=["*.safetensors", "*.json"])
    else:
        model_dir = model_id_or_path

    with open(os.path.join(model_dir, "config.json"), "r") as f:
        config = json.load(f)

    tok_path = os.path.join(model_dir, "tokenizer.json")
    with open(tok_path, "rb") as f:
        tokenizer_bytes = f.read()

    dim = config.get("hidden_size", 2048)
    hidden_dim = config.get("intermediate_size", 5632)
    n_layers = config.get("num_hidden_layers", 22)
    n_heads = config.get("num_attention_heads", 32)
    n_kv_heads = config.get("num_key_value_heads", n_heads)
    head_dim = config.get("head_dim", dim // n_heads)
    vocab_size = config.get("vocab_size", 32000)
    rope_theta = float(config.get("rope_theta", 10000.0))
    rms_eps = float(config.get("rms_norm_eps", 1e-5))
    eos_ids = collect_eos_ids(model_dir, config)

    print(f"\n[ExisQuant]:")
    print(f"  • sew in a tokenizer: {len(tokenizer_bytes)/1024/1024:.2f} MB")
    print(f"  • Architecture: {n_layers} layers, dim={dim}, n_heads={n_heads}, head_dim={head_dim}, vocab={vocab_size}, rope_theta={rope_theta}, rms_eps={rms_eps}, eos={eos_ids}\n")

    safetensor_files = sorted([os.path.join(model_dir, f) for f in os.listdir(model_dir) if f.endswith(".safetensors")])
    tensor_entries = []
    raw_data_chunks = []
    current_data_offset = 0

    embed_tokens_tensor = None

    for sf_path in safetensor_files:
        print(f"  -> Processing: {os.path.basename(sf_path)}...")
        with safe_open(sf_path, framework="pt", device="cpu") as f:
            for tensor_name in f.keys():
                tensor = f.get_tensor(tensor_name)
                shape = list(tensor.shape)

                if "embed_tokens" in tensor_name:
                    embed_tokens_tensor = tensor.clone()

                is_fp16 = "norm" in tensor_name or "bias" in tensor_name or "embed" in tensor_name or len(shape) == 1

                if is_fp16:
                    quant_type = TYPE_FP16
                    tensor_bytes = tensor.to(torch.float16).numpy().tobytes()
                else:
                    quant_type = TYPE_Q4_EXIS
                    tensor_bytes = quantize_w4_block32(tensor.to(torch.float32).flatten())

                tensor_entries.append({
                    "name": tensor_name,
                    "shape": shape,
                    "type": quant_type,
                    "offset": current_data_offset,
                    "size": len(tensor_bytes)
                })
                pad = (-len(tensor_bytes)) % ALIGN
                raw_data_chunks.append(tensor_bytes + b"\x00" * pad)
                current_data_offset += len(tensor_bytes) + pad

    has_lm_head = any(e["name"] == "lm_head.weight" for e in tensor_entries)
    if not has_lm_head and embed_tokens_tensor is not None:
        print("  [Tied Embeddings] lm_head.weight...")
        lm_bytes = quantize_w4_block32(embed_tokens_tensor.to(torch.float32).flatten())
        tensor_entries.append({
            "name": "lm_head.weight",
            "shape": list(embed_tokens_tensor.shape),
            "type": TYPE_Q4_EXIS,
            "offset": current_data_offset,
            "size": len(lm_bytes)
        })
        pad = (-len(lm_bytes)) % ALIGN
        raw_data_chunks.append(lm_bytes + b"\x00" * pad)
        current_data_offset += len(lm_bytes) + pad

    meta_bytes = struct.pack("<IIIIIIIf", dim, hidden_dim, n_layers, n_heads, n_kv_heads, head_dim, vocab_size, rope_theta)

    meta_bytes += struct.pack("<fI", rms_eps, len(eos_ids)) + struct.pack(f"<{len(eos_ids)}I", *eos_ids)
    table_size = sum(4 + len(e["name"].encode('utf-8')) + 4 + (len(e["shape"]) * 8) + 4 + 8 for e in tensor_entries)
    header_total = 32 + len(meta_bytes) + len(tokenizer_bytes) + table_size
    aligned_data_start = (header_total + 127) & ~127

    print(f"\nwrite {output_file}...")
    with open(output_file, "wb") as out:
        out.write(struct.pack("<IIQQQ", MAGIC, VERSION, len(tensor_entries), len(meta_bytes), len(tokenizer_bytes)))
        out.write(meta_bytes)
        out.write(tokenizer_bytes)

        for entry in tensor_entries:
            name_bytes = entry["name"].encode('utf-8')
            out.write(struct.pack("<I", len(name_bytes)))
            out.write(name_bytes)
            out.write(struct.pack("<I", len(entry["shape"])))
            for d in entry["shape"]:
                out.write(struct.pack("<Q", d))
            out.write(struct.pack("<I", entry["type"]))
            out.write(struct.pack("<Q", aligned_data_start + entry["offset"]))

        pad_len = aligned_data_start - out.tell()
        if pad_len > 0:
            out.write(b'\x00' * pad_len)

        for chunk in raw_data_chunks:
            out.write(chunk)

    print(f"READY!Model saved: {output_file} ({os.path.getsize(output_file)/1024/1024:.2f} MB)")

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="HF safetensors -> EXIQ v4 (Q4 block-32)")
    ap.add_argument("model", help="HF repo id or local directory (llama / qwen2 / mistral architecture)")
    ap.add_argument("output", help="output .exiq file")
    args = ap.parse_args()
    convert_hf_model_to_exiq_v4(model_id_or_path=args.model, output_file=args.output)
