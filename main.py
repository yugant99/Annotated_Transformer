import math
import copy
import time
import argparse
import random
from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.nn.functional import log_softmax
from torch.optim.lr_scheduler import LambdaLR


def get_device() -> torch.device:
    """Select best available device: Apple MPS, CUDA, or CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


DEVICE = get_device()


# ======================================
# Core Transformer components
# ======================================
class LayerNorm(nn.Module):
    """Layer normalization with learnable scale and bias."""

    def __init__(self, features: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(features))
        self.bias = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)
        return self.scale * (x - mean) / (std + self.eps) + self.bias


class SublayerConnection(nn.Module):
    """Residual connection around a sublayer with dropout and pre-norm."""

    def __init__(self, size: int, dropout: float) -> None:
        super().__init__()
        self.norm = LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, sublayer) -> torch.Tensor:
        return x + self.dropout(sublayer(self.norm(x)))


def attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | None = None,
    dropout: nn.Dropout | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Scaled dot-product attention."""
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    p_attn = scores.softmax(dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    return torch.matmul(p_attn, value), p_attn


def clones(module: nn.Module, N: int) -> nn.ModuleList:
    """Produce N identical layers."""
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


class MultiHeadedAttention(nn.Module):
    def __init__(self, num_heads: int, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.d_k = d_model // num_heads
        self.num_heads = num_heads
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        self.attn = None
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if mask is not None:
            mask = mask.unsqueeze(1)  # broadcast to heads
        batch_size = query.size(0)

        # 1) linear projections and split heads
        query, key, value = [
            lin(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
            for lin, x in zip(self.linears, (query, key, value))
        ]

        # 2) attention
        x, self.attn = attention(query, key, value, mask=mask, dropout=self.dropout)

        # 3) concat heads
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)
        return self.linears[-1](x)


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_2(self.dropout(self.w_1(x).relu()))


class EncoderLayer(nn.Module):
    def __init__(self, size: int, self_attn: nn.Module, feed_forward: nn.Module, dropout: float) -> None:
        super().__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 2)
        self.size = size

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))
        return self.sublayer[1](x, self.feed_forward)


class DecoderLayer(nn.Module):
    def __init__(
        self,
        size: int,
        self_attn: nn.Module,
        src_attn: nn.Module,
        feed_forward: nn.Module,
        dropout: float,
    ) -> None:
        super().__init__()
        self.size = size
        self.self_attn = self_attn
        self.src_attn = src_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 3)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        src_mask: torch.Tensor,
        tgt_mask: torch.Tensor,
    ) -> torch.Tensor:
        m = memory
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, tgt_mask))
        x = self.sublayer[1](x, lambda x: self.src_attn(x, m, m, src_mask))
        return self.sublayer[2](x, self.feed_forward)


class Encoder(nn.Module):
    def __init__(self, layer: nn.Module, N: int) -> None:
        super().__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class Decoder(nn.Module):
    def __init__(self, layer: nn.Module, N: int) -> None:
        super().__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)

    def forward(
        self, x: torch.Tensor, memory: torch.Tensor, src_mask: torch.Tensor, tgt_mask: torch.Tensor
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.norm(x)


class Embeddings(nn.Module):
    def __init__(self, d_model: int, vocab_size: int) -> None:
        super().__init__()
        self.lut = nn.Embedding(vocab_size, d_model)
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lut(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float, max_len: int = 5000) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-(math.log(10000.0) / d_model)))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class Generator(nn.Module):
    def __init__(self, d_model: int, vocab_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return log_softmax(self.proj(x), dim=-1)


class EncoderDecoder(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        decoder: nn.Module,
        src_embed: nn.Module,
        tgt_embed: nn.Module,
        generator: nn.Module,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.generator = generator

    def forward(self, src: torch.Tensor, tgt: torch.Tensor, src_mask: torch.Tensor, tgt_mask: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(src, src_mask), src_mask, tgt, tgt_mask)

    def encode(self, src: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.src_embed(src), src_mask)

    def decode(
        self, memory: torch.Tensor, src_mask: torch.Tensor, tgt: torch.Tensor, tgt_mask: torch.Tensor
    ) -> torch.Tensor:
        return self.decoder(self.tgt_embed(tgt), memory, src_mask, tgt_mask)


def subsequent_mask(size: int) -> torch.Tensor:
    """Mask out subsequent positions (causal mask)."""
    attn_shape = (1, size, size)
    subsequent = torch.triu(torch.ones(attn_shape, dtype=torch.uint8), diagonal=1)
    return subsequent == 0


def make_model(
    src_vocab: int,
    tgt_vocab: int,
    N: int = 2,
    d_model: int = 256,
    d_ff: int = 512,
    h: int = 4,
    dropout: float = 0.1,
) -> EncoderDecoder:
    """Construct a small Transformer model."""
    c = copy.deepcopy
    attn = MultiHeadedAttention(h, d_model)
    ff = PositionwiseFeedForward(d_model, d_ff, dropout)
    position = PositionalEncoding(d_model, dropout)
    model = EncoderDecoder(
        Encoder(EncoderLayer(d_model, c(attn), c(ff), dropout), N),
        Decoder(DecoderLayer(d_model, c(attn), c(attn), c(ff), dropout), N),
        nn.Sequential(Embeddings(d_model, src_vocab), c(position)),
        nn.Sequential(Embeddings(d_model, tgt_vocab), c(position)),
        Generator(d_model, tgt_vocab),
    )
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    return model.to(DEVICE)


# ======================================
# Training utilities
# ======================================
@dataclass
class TrainState:
    step: int = 0
    accum_step: int = 0
    samples: int = 0
    tokens: int = 0


class Batch:
    """Holds a batch with masks and shifted target."""

    def __init__(self, src: torch.Tensor, tgt: torch.Tensor | None = None, pad: int = 0) -> None:
        self.src = src
        self.src_mask = (src != pad).unsqueeze(-2)
        if tgt is not None:
            self.tgt = tgt[:, :-1]
            self.tgt_y = tgt[:, 1:]
            self.tgt_mask = self.make_std_mask(self.tgt, pad)
            self.ntokens = (self.tgt_y != pad).data.sum()

    @staticmethod
    def make_std_mask(tgt: torch.Tensor, pad: int) -> torch.Tensor:
        tgt_mask = (tgt != pad).unsqueeze(-2)
        tgt_mask = tgt_mask & subsequent_mask(tgt.size(-1)).type_as(tgt_mask.data)
        return tgt_mask


class LabelSmoothing(nn.Module):
    """KL-div label smoothing."""

    def __init__(self, size: int, padding_idx: int, smoothing: float = 0.0) -> None:
        super().__init__()
        self.criterion = nn.KLDivLoss(reduction="sum")
        self.padding_idx = padding_idx
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.size = size

    def forward(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        assert x.size(1) == self.size
        true_dist = x.detach().clone()
        true_dist.fill_(self.smoothing / (self.size - 2))
        true_dist.scatter_(1, target.data.unsqueeze(1), self.confidence)
        true_dist[:, self.padding_idx] = 0
        mask = torch.nonzero(target.data == self.padding_idx, as_tuple=False)
        if mask.dim() > 0:
            true_dist.index_fill_(0, mask.squeeze(), 0.0)
        return self.criterion(x, true_dist)


class SimpleLossCompute:
    def __init__(self, generator: nn.Module, criterion: nn.Module) -> None:
        self.generator = generator
        self.criterion = criterion

    def __call__(self, x: torch.Tensor, y: torch.Tensor, norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.generator(x)
        loss = self.criterion(
            x.contiguous().view(-1, x.size(-1)), y.contiguous().view(-1)
        ) / norm
        return loss.data * norm, loss


def rate(step: int, model_size: int, factor: float, warmup: int) -> float:
    if step == 0:
        step = 1
    return factor * (model_size ** (-0.5) * min(step ** (-0.5), step * warmup ** (-1.5)))


def run_epoch(
    data_iter,
    model: EncoderDecoder,
    loss_compute: SimpleLossCompute,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
    mode: str = "train",
    accum_iter: int = 1,
    train_state: TrainState = TrainState(),
):
    start = time.time()
    total_tokens = 0
    total_loss = 0
    tokens = 0
    n_accum = 0

    model.train() if mode.startswith("train") else model.eval()

    for i, batch in enumerate(data_iter, 1):
        out = model.forward(batch.src, batch.tgt, batch.src_mask, batch.tgt_mask)
        loss, loss_node = loss_compute(out, batch.tgt_y, batch.ntokens)

        if mode.startswith("train"):
            loss_node.backward()
            train_state.step += 1
            train_state.samples += batch.src.shape[0]
            train_state.tokens += batch.ntokens
            if i % accum_iter == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                n_accum += 1
                scheduler.step()

        total_loss += loss
        total_tokens += batch.ntokens
        tokens += batch.ntokens

        if mode.startswith("train") and i % 40 == 1:
            lr = optimizer.param_groups[0]["lr"]
            elapsed = time.time() - start
            print(
                f"Step {i:6d} | Accum {n_accum:3d} | Loss {loss.item()/batch.ntokens:.3f} | Tok/s {tokens/elapsed:7.1f} | LR {lr:.2e}"
            )
            start = time.time()
            tokens = 0

        del loss
        del loss_node

    return total_loss / total_tokens, train_state


def greedy_decode(
    model: EncoderDecoder,
    src: torch.Tensor,
    src_mask: torch.Tensor,
    max_len: int,
    start_symbol: int,
) -> torch.Tensor:
    memory = model.encode(src, src_mask)
    ys = torch.zeros(src.size(0), 1, dtype=torch.long, device=src.device).fill_(start_symbol)
    for _ in range(max_len - 1):
        out = model.decode(memory, src_mask, ys, subsequent_mask(ys.size(1)).to(src.device))
        prob = model.generator(out[:, -1])
        _, next_word = torch.max(prob, dim=1)
        next_word = next_word.unsqueeze(1)
        ys = torch.cat([ys, next_word], dim=1)
    return ys


# ======================================
# Data: synthetic copy task
# ======================================
def data_gen(V: int, batch_size: int, nbatches: int, seq_len: int = 12):
    for _ in range(nbatches):
        data = torch.randint(1, V, size=(batch_size, seq_len), device=DEVICE)
        data[:, 0] = 1  # start token
        src = data.clone().detach()
        tgt = data.clone().detach()
        yield Batch(src, tgt, pad=0)


# ======================================
# Optional: tiny TSV parallel data loader
# ======================================
PAD, BOS, EOS, UNK = 0, 1, 2, 3


def read_tiny_tsv(path: str) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if "\t" in line:
                s, t = line.rstrip("\n").split("\t", 1)
                pairs.append((s, t))
    return pairs


def build_vocab_from_pairs(pairs: List[Tuple[str, str]], side: int, min_freq: int = 1) -> tuple[dict, list]:
    from collections import Counter

    texts = [p[side] for p in pairs]
    counter = Counter(tok for sent in texts for tok in sent.split())
    itos = ["<pad>", "<s>", "</s>", "<unk>"] + [w for w, c in counter.items() if c >= min_freq]
    stoi = {w: i for i, w in enumerate(itos)}
    return stoi, itos


def encode_sentence(sent: str, stoi: dict, max_len: int) -> torch.Tensor:
    ids = [BOS] + [stoi.get(tok, UNK) for tok in sent.split()] + [EOS]
    ids = ids[:max_len]
    return torch.tensor(ids, dtype=torch.long, device=DEVICE)


def collate_tiny(
    batch: List[Tuple[str, str]], src_stoi: dict, tgt_stoi: dict, max_len: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    src_ids = [encode_sentence(s, src_stoi, max_len) for s, _ in batch]
    tgt_ids = [encode_sentence(t, tgt_stoi, max_len) for _, t in batch]
    max_s = max(x.size(0) for x in src_ids)
    max_t = max(x.size(0) for x in tgt_ids)
    src = torch.stack([torch.cat([x, torch.full((max_s - x.size(0),), PAD, device=DEVICE)]) for x in src_ids])
    tgt = torch.stack([torch.cat([x, torch.full((max_t - x.size(0),), PAD, device=DEVICE)]) for x in tgt_ids])
    return src, tgt


def tiny_data_iter(path: str, batch_size: int, max_len: int, shuffle: bool = True):
    pairs = read_tiny_tsv(path)
    if shuffle:
        random.shuffle(pairs)
    src_stoi, _ = build_vocab_from_pairs(pairs, side=0)
    tgt_stoi, _ = build_vocab_from_pairs(pairs, side=1)
    vocab_sizes = (len(src_stoi), len(tgt_stoi))
    # Build batches
    for i in range(0, len(pairs), batch_size):
        batch_pairs = pairs[i : i + batch_size]
        src, tgt = collate_tiny(batch_pairs, src_stoi, tgt_stoi, max_len)
        yield Batch(src, tgt, pad=PAD)
    return vocab_sizes


# ======================================
# Entry point
# ======================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal Transformer (Annotated Transformer style)")
    parser.add_argument("--task", choices=["copy", "tiny"], default="copy", help="copy: synthetic; tiny: TSV parallel")
    parser.add_argument("--tiny_path", type=str, default="data/tiny.tsv", help="Path to tiny TSV data (src\tgt)")
    parser.add_argument("--vocab", type=int, default=32, help="Vocab size for copy task")
    parser.add_argument("--seq_len", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=400)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--d_ff", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--smooth", type=float, default=0.0)
    parser.add_argument("--tiny_max_len", type=int, default=24)
    args = parser.parse_args()

    torch.manual_seed(42)
    random.seed(42)

    print(f"Using device: {DEVICE}")

    if args.task == "copy":
        V = args.vocab
        model = make_model(V, V, N=args.layers, d_model=args.d_model, d_ff=args.d_ff, h=args.heads, dropout=args.dropout)
        criterion = LabelSmoothing(size=V, padding_idx=0, smoothing=args.smooth).to(DEVICE)
        optimizer = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
        scheduler = LambdaLR(optimizer=optimizer, lr_lambda=lambda step: rate(step, args.d_model, factor=1.0, warmup=args.warmup))
        loss_compute = SimpleLossCompute(model.generator, criterion)

        for epoch in range(args.epochs):
            print(f"Epoch {epoch + 1}/{args.epochs}")
            run_epoch(data_gen(V, args.batch_size, nbatches=50, seq_len=args.seq_len), model, loss_compute, optimizer, scheduler, mode="train")
            with torch.no_grad():
                val_loss, _ = run_epoch(
                    data_gen(V, args.batch_size, nbatches=10, seq_len=args.seq_len),
                    model,
                    loss_compute,
                    optimizer,
                    LambdaLR(optimizer, lr_lambda=lambda s: 1.0),
                    mode="eval",
                )
            print(f"Val loss: {val_loss.item():.4f}")

        # Demo greedy decoding
        src = torch.randint(1, V, size=(1, args.seq_len), device=DEVICE)
        src[0, 0] = 1
        src_mask = torch.ones(1, 1, args.seq_len, device=DEVICE)
        out = greedy_decode(model, src, src_mask, max_len=args.seq_len, start_symbol=1)
        print("Source: ", src.tolist())
        print("Decoded:", out.tolist())

    else:  # tiny TSV
        # Read once to get vocab sizes
        pairs = read_tiny_tsv(args.tiny_path)
        src_stoi, _ = build_vocab_from_pairs(pairs, side=0)
        tgt_stoi, _ = build_vocab_from_pairs(pairs, side=1)
        V_src, V_tgt = len(src_stoi), len(tgt_stoi)

        model = make_model(V_src, V_tgt, N=args.layers, d_model=args.d_model, d_ff=args.d_ff, h=args.heads, dropout=args.dropout)
        criterion = LabelSmoothing(size=V_tgt, padding_idx=PAD, smoothing=args.smooth).to(DEVICE)
        optimizer = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
        scheduler = LambdaLR(optimizer=optimizer, lr_lambda=lambda step: rate(step, args.d_model, factor=1.0, warmup=args.warmup))
        loss_compute = SimpleLossCompute(model.generator, criterion)

        def epoch_iter():
            random.shuffle(pairs)
            for i in range(0, len(pairs), args.batch_size):
                batch_pairs = pairs[i : i + args.batch_size]
                src, tgt = collate_tiny(batch_pairs, src_stoi, tgt_stoi, args.tiny_max_len)
                yield Batch(src, tgt, pad=PAD)

        for epoch in range(args.epochs):
            print(f"Epoch {epoch + 1}/{args.epochs}")
            run_epoch(epoch_iter(), model, loss_compute, optimizer, scheduler, mode="train")

        # Greedy decode first few examples
        demo_pairs = pairs[:3]
        for s, _ in demo_pairs:
            src = encode_sentence(s, src_stoi, args.tiny_max_len).unsqueeze(0)
            src_mask = (src != PAD).unsqueeze(1)
            out = greedy_decode(model, src, src_mask, max_len=args.tiny_max_len, start_symbol=BOS)[0]
            print("Input:", s)
            print("Output IDs:", out.tolist())


if __name__ == "__main__":
    main()


