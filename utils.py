# Implement Qwen 3 and import safetensors in.

from dataclasses import dataclass
import math
import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, emb_dim: int, epsilon: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(emb_dim))
        self.epsilon = epsilon

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        X_fp32 = X.float()
        var = X_fp32.pow(2).mean(dim=-1, keepdim=True)
        X_normed = X_fp32 * torch.rsqrt(var + self.epsilon)
        return X_normed.to(X.dtype) * self.weight


class RoPE(nn.Module):
    def __init__(self, head_dim: int, base: float = 1000000.0, max_seq_len: int = 2048):
        super().__init__()
        self.head_dim = head_dim
        self.base = base
        theta = 1.0 / (self.base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        idx = torch.arange(0, max_seq_len).float()

        idx_theta = torch.einsum("x,y->xy", idx, theta)  # (max_seq_len, head_dim / 2)
        idx_theta2 = torch.cat([idx_theta, idx_theta], dim=-1)  # (max_seq_len, head_dim)

        # FIX: persistent=False để không đòi key này khi load safetensors
        self.register_buffer("cos_theta", idx_theta2.cos(), persistent=False)
        self.register_buffer("sin_theta", idx_theta2.sin(), persistent=False)

    def neg_half(self, X: torch.Tensor) -> torch.Tensor:
        d_2 = self.head_dim // 2
        return torch.cat([-X[..., d_2:], X[..., :d_2]], dim=-1)

    def forward(self, X: torch.Tensor,start_pos : int = 0) -> torch.Tensor:
        """With X shape [B, num_heads, seq, head_dim]"""
        if X.ndim != 4:
            raise ValueError(f"X must have 4 dims [B, num_heads, seq, head_dim], got {X.ndim}")
        seq_len = X.shape[2]
        cos = self.cos_theta[start_pos:seq_len + start_pos].to(X.dtype)[None, None, :, :]
        sin = self.sin_theta[start_pos:seq_len + start_pos].to(X.dtype)[None, None, :, :]
        return X * cos + self.neg_half(X) * sin


class Qwen3MLP(nn.Module):
    def __init__(self, emb_dim: int, hidden_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(emb_dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(emb_dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, emb_dim, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        out1 = self.act_fn(self.gate_proj(X))
        out2 = self.up_proj(X)
        return self.down_proj(out1 * out2)


class Qwen3Attention(nn.Module):
    def __init__(
        self,
        emb_dim: int,
        epsilon: float = 1e-6,
        num_heads: int = 16,
        num_kv_heads: int = 8,
        head_dim: int | None = None,
        max_seq_len: int = 2048,
        rope_base: float = 1000000.0,
    ):
        super().__init__()
        # FIX: tách riêng num_kv_heads và head_dim thay vì hard-code emb_dim * 2 và num_heads // 2
        self.emb_dim = emb_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim if head_dim is not None else emb_dim // num_heads
        assert self.num_heads % self.num_kv_heads == 0

        self.q_proj = nn.Linear(emb_dim, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(emb_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(emb_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, emb_dim, bias=False)

        self.q_norm = RMSNorm(self.head_dim, epsilon)
        self.k_norm = RMSNorm(self.head_dim, epsilon)
        self.rotary_emb = RoPE(self.head_dim, base=rope_base, max_seq_len=max_seq_len)

        self.register_buffer(
            "masking",
            torch.tril(torch.ones((max_seq_len, max_seq_len), dtype=torch.bool)),
            persistent=False,
        )

    def forward(self, X: torch.Tensor,kv_cache : tuple[torch.Tensor,torch.Tensor] | None = None,start_pos : int = 0) -> torch.Tensor:
        B, seq, _ = X.shape
        Q = self.q_proj(X).reshape(B, seq, self.num_heads, self.head_dim)
        Q = self.q_norm(Q).transpose(1, 2)  # (B, num_heads, seq, head_dim)
        K = self.k_proj(X).reshape(B, seq, self.num_kv_heads, self.head_dim)
        K = self.k_norm(K).transpose(1, 2)  # (B, num_kv_heads, seq, head_dim)

        V = self.v_proj(X).reshape(B, seq, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # FIX: áp dụng RoPE sau QK-Norm
        Q = self.rotary_emb(Q,start_pos=start_pos)
        K = self.rotary_emb(K,start_pos = start_pos)

        if kv_cache is not None:
            k_cache = kv_cache[0] # (B, num_kv_heads, cache_len, head_dim)
            v_cache = kv_cache[1]
            K = torch.cat([k_cache,K],dim = -2)
            V = torch.cat([v_cache,V],dim = -2)

        kv_cache = (K,V)
        num_kv_groups = self.num_heads // self.num_kv_heads
        K = K.repeat_interleave(num_kv_groups, dim=1)
        V = V.repeat_interleave(num_kv_groups, dim=1)

        attn = (Q @ K.transpose(-1, -2)) / math.sqrt(self.head_dim)
        if start_pos: # This mean we use KV Cache:
            kv_seq_len = seq + k_cache.shape[2]
        else:
            kv_seq_len = seq
        logits = attn.masked_fill(~self.masking[start_pos:seq+start_pos, :kv_seq_len], float("-inf"))
        scores = torch.softmax(logits, dim=-1, dtype=torch.float32).to(Q.dtype)
        O = (scores @ V).transpose(1, 2).reshape(B, seq, self.num_heads * self.head_dim)
        return self.o_proj(O), kv_cache


class Qwen3DecoderLayer(nn.Module):
    def __init__(
        self,
        emb_dim: int,
        hidden_dim: int,
        epsilon: float = 1e-6,
        num_heads: int = 16,
        num_kv_heads: int = 8,
        head_dim: int | None = None,
        max_seq_len: int = 2048,
        rope_base: float = 1000000.0,
    ):
        super().__init__()
        self.input_layernorm = RMSNorm(emb_dim, epsilon)
        self.self_attn = Qwen3Attention(
            emb_dim=emb_dim,
            epsilon=epsilon,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            max_seq_len=max_seq_len,
            rope_base=rope_base,
        )
        self.post_attention_layernorm = RMSNorm(emb_dim, epsilon)
        self.mlp = Qwen3MLP(emb_dim, hidden_dim)

    def forward(self, X: torch.Tensor,kv_cache : tuple[torch.Tensor,torch.Tensor] | None = None,start_pos : int = 0) -> torch.Tensor:
        output, kv_cache = self.self_attn(self.input_layernorm(X),kv_cache = kv_cache,start_pos=start_pos)
        X = X + output
        X = X + self.mlp(self.post_attention_layernorm(X))
        return X,kv_cache


@dataclass
class Qwen3Config:
    """Cấu hình mặc định khớp Qwen3-0.6B (trừ max_seq_len giữ 2048 để tránh tốn RAM cho masking buffer)."""

    vocab_size: int = 151936
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int | None = 128
    rms_norm_eps: float = 1e-6
    max_seq_len: int = 2048
    rope_theta: float = 1000000.0
    tie_word_embeddings: bool = True


class Qwen3Model(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.config = config
        self.layers = nn.ModuleList(
            [
                Qwen3DecoderLayer(
                    emb_dim=config.hidden_size,
                    hidden_dim=config.intermediate_size,
                    epsilon=config.rms_norm_eps,
                    num_heads=config.num_attention_heads,
                    num_kv_heads=config.num_key_value_heads,
                    head_dim=config.head_dim,
                    max_seq_len=config.max_seq_len,
                    rope_base=config.rope_theta,
                )
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.kv_cache_list = [None] * config.num_hidden_layers

    def forward(self, input_ids: torch.Tensor,start_pos : int = 0) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        for idx,layer in enumerate(self.layers):
            hidden_states,kv_cache = layer(hidden_states,self.kv_cache_list[idx],start_pos)
            self.kv_cache_list[idx] = kv_cache
        return self.norm(hidden_states)
    
    def reset_kv_cache(self):
        self.kv_cache_list = [None] * self.config.num_hidden_layers


class Qwen3ForCausalLM(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.config = config
        self.model = Qwen3Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids: torch.Tensor,start_pos : int = 0) -> torch.Tensor:
        hidden_states = self.model(input_ids,start_pos=start_pos)
        return self.lm_head(hidden_states)
    

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
        eos_token_id: int | list[int] | None = None,
        turn_KVC_on : bool = True,
    ) -> torch.Tensor:
        '''
        This is static Batching, it won't stop until all of seq in a batch hit eos token.
        '''
        start_pos = 0

        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)

        device = self.lm_head.weight.device
        generated = input_ids.to(device)

        eos_ids: set[int] = set()
        if eos_token_id is not None:
            eos_ids = {eos_token_id} if isinstance(eos_token_id, int) else set(eos_token_id)

        finished = torch.zeros(generated.shape[0], dtype=torch.bool, device=device)
        for i in range(max_new_tokens):
            if generated.shape[1] >= self.config.max_seq_len:
                break

            if not turn_KVC_on:
                self.model.reset_kv_cache()
                next_logits = self.forward(generated, start_pos=0)[:, -1, :]
            elif i == 0:
                next_logits = self.forward(generated, start_pos)[:, -1, :]
                start_pos += generated.shape[1]
            else:
                next_logits = self.forward(next_token, start_pos)[:, -1, :]
                start_pos += 1


            if temperature <= 0.0:
                next_token = next_logits.argmax(dim=-1, keepdim=True)
            else:
                next_logits = next_logits.float() / temperature
                if top_k is not None and top_k > 0:
                    k = min(top_k, next_logits.size(-1))
                    top_vals, _ = torch.topk(next_logits, k, dim=-1)
                    cutoff = top_vals[:, -1].unsqueeze(-1) # Threshold is the smallest num in top_vals
                    next_logits = next_logits.masked_fill(next_logits < cutoff, float("-inf"))

                if top_p is not None and 0.0 < top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_logits, descending=True, dim=-1)
                    cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_remove = cumulative_probs > top_p
                    sorted_remove[:, 1:] = sorted_remove[:, :-1].clone()
                    sorted_remove[:, 0] = False
                    remove_mask = torch.zeros_like(sorted_remove).scatter(1, sorted_indices, sorted_remove)
                    next_logits = next_logits.masked_fill(remove_mask, float("-inf"))

                probs = torch.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            generated = torch.cat([generated, next_token], dim=1)

            if eos_ids:
                is_eos = torch.zeros_like(finished)
                for eid in eos_ids:
                    is_eos |= next_token.squeeze(-1) == eid
                finished |= is_eos
                if finished.all():
                    break
        self.model.reset_kv_cache()
        return generated


