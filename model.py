import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoTokenizer, PreTrainedTokenizerBase
import time
try:
    from vi_serve.utils import Qwen3Config, Qwen3ForCausalLM
except ImportError:
    from utils import Qwen3Config, Qwen3ForCausalLM


def load_config(model_dir: str | Path, max_seq_len: int = 2048) -> Qwen3Config:
    """Đọc config.json theo chuẩn HuggingFace và chuyển thành Qwen3Config."""
    config_path = Path(model_dir) / "config.json"
    with config_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    return Qwen3Config(
        vocab_size=raw["vocab_size"],
        hidden_size=raw["hidden_size"],
        intermediate_size=raw["intermediate_size"],
        num_hidden_layers=raw["num_hidden_layers"],
        num_attention_heads=raw["num_attention_heads"],
        num_key_value_heads=raw.get("num_key_value_heads", raw["num_attention_heads"]),
        head_dim=raw.get("head_dim"),
        rms_norm_eps=raw.get("rms_norm_eps", 1e-6),
        max_seq_len=min(raw.get("max_position_embeddings", max_seq_len), max_seq_len),
        rope_theta=float(raw.get("rope_theta", 1000000.0)),
        tie_word_embeddings=raw.get("tie_word_embeddings", True),
    )


def load_weights(
    model: Qwen3ForCausalLM,
    model_dir: str | Path,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> Qwen3ForCausalLM:
    """Nạp trọng số từ file hoặc thư mục chứa các file .safetensors vào model."""
    model.to(device=device, dtype=dtype)

    path = Path(model_dir)
    if path.is_file():
        safetensor_files = [path]
    else:
        safetensor_files = sorted(path.glob("*.safetensors"))

    if not safetensor_files:
        raise FileNotFoundError(f"Không tìm thấy file .safetensors nào trong: {path}")

    params = dict(model.named_parameters(remove_duplicate=False))
    loaded: set[str] = set()
    unexpected: list[str] = []

    with torch.no_grad():
        for sf_path in safetensor_files:
            with safe_open(sf_path, framework="pt", device=str(device)) as f:
                for name in f.keys():
                    if name not in params:
                        unexpected.append(name)
                        continue
                    tensor = f.get_tensor(name)
                    target = params[name]
                    if tensor.shape != target.shape:
                        raise RuntimeError(
                            f"Sai shape ở '{name}': checkpoint {tuple(tensor.shape)} != model {tuple(target.shape)}"
                        )
                    target.copy_(tensor.to(dtype=target.dtype))
                    loaded.add(name)

    missing = set(params.keys()) - loaded
    if model.config.tie_word_embeddings and "model.embed_tokens.weight" in loaded:
        missing.discard("lm_head.weight")

    if missing or unexpected:
        raise RuntimeError(f"Lỗi khớp weight - missing: {sorted(missing)}, unexpected: {sorted(unexpected)}")

    return model


def load_qwen3(
    model_dir: str | Path,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = torch.bfloat16,
    max_seq_len: int = 2048,
) -> tuple[Qwen3ForCausalLM, PreTrainedTokenizerBase]:
    """Khởi tạo Qwen3ForCausalLM từ thư mục HuggingFace, nạp weight safetensors và tokenizer."""
    config = load_config(model_dir, max_seq_len=max_seq_len)
    model = Qwen3ForCausalLM(config)
    load_weights(model, model_dir, device=device, dtype=dtype)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    return model, tokenizer

def test(input : str,kv_cache : bool = True):
    model,tokenizer = load_qwen3("/home/trinhkhng/CODING/nanovLLM/vi_serve/model_dir/qwen3-0.6b")
    input_ids = tokenizer.encode(input, return_tensors="pt")
    start = time.time()
    out = model.generate(input_ids, max_new_tokens=32, temperature=0.7, top_p=0.9, eos_token_id=tokenizer.eos_token_id,turn_KVC_on=kv_cache)
    print(tokenizer.decode(out[0], skip_special_tokens=True))
    end = time.time()
    print(f"Time to process that input is:{end - start:.2f}")
    

if __name__ == "__main__":
    text = "A wiki is a collaborative website or software platform that lets multiple users create, edit, and organize linked pages directly in a web browser. The word comes from the Hawaiian term wiki-wiki, meaning quick, named after the first wiki website, WikiWikiWeb."
    test(text,False)

