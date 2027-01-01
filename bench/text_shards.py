"""Real pretraining text & BPE shard loader (ClimbMix / FineWeb / NanoChat .bin / .parquet / .txt).

Provides:
- Authentic BPE tokenization via ``tiktoken`` (``gpt2``, ``r50k_base``, ``cl100k_base``, ``o200k_base``)
  or UTF-8 byte fallback, plus automatic detection of ``modded-nanogpt`` / ``nanochat`` headered
  ``.bin`` shards, ``.npy``, ``.pt``, ``.jsonl``/``.jsonl.gz``, and HuggingFace ``.parquet`` shards.
- Optional 1-shard HuggingFace fetcher for real **NVIDIA ClimbMix** (``karpathy/climbmix-400b-shuffle``)
  and **FineWeb-Edu** (``HuggingFaceFW/fineweb-edu``) distributions.
- **Long-Tail / Rare-Entity Recall** evaluation mask: identifies rare tokens in held-out validation
  documents that also appeared in the persistent multi-thousand-chunk rolling corpus KB so we directly
  measure external knowledge retrieval lift alongside overall held-out NLL, PPL, and Bits-per-Byte (BPB).
"""

from __future__ import annotations

from collections import Counter
import gzip
import json
import math
from pathlib import Path
import random
import struct
from typing import Any, Sequence

import numpy as np
import torch

__all__ = [
    "HF_DATASET_PRESETS",
    "fetch_hf_text_shard",
    "RealTextShardBenchmark",
]

HF_DATASET_PRESETS: dict[str, tuple[str, str]] = {
    "climbmix": ("karpathy/climbmix-400b-shuffle", "shard_00000.parquet"),
    "fineweb-edu": ("HuggingFaceFW/fineweb-edu", "sample/10BT/000_00000.parquet"),
    "fineweb": ("HuggingFaceFW/fineweb", "sample/10BT/000_00000.parquet"),
}

_NANOGPT_MAGIC_V1 = 20240520
_NANOGPT_MAGIC_V2 = 20241215


def fetch_hf_text_shard(
    dataset_name: str,
    *,
    cache_dir: str | Path | None = None,
) -> Path:
    """Download a single real pretraining parquet shard (ClimbMix or FineWeb-Edu) via huggingface_hub."""
    from huggingface_hub import HfApi, hf_hub_download

    key = dataset_name.strip().lower()
    if key in HF_DATASET_PRESETS:
        repo_id, filename = HF_DATASET_PRESETS[key]
    elif ":" in dataset_name:
        repo_id, filename = dataset_name.split(":", 1)
    else:
        repo_id = dataset_name
        # Auto-discover first parquet file in dataset repo
        api = HfApi()
        files = [f for f in api.list_repo_files(repo_id=repo_id, repo_type="dataset") if f.endswith(".parquet")]
        if not files:
            raise ValueError(f"No .parquet shards found in HuggingFace dataset {repo_id!r}")
        filename = sorted(files)[0]

    local_cache = Path(cache_dir) if cache_dir is not None else (Path.home() / ".cache" / "lattice-memory" / "shards")
    local_cache.mkdir(parents=True, exist_ok=True)
    try:
        path_str = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
            local_dir=str(local_cache / repo_id.replace("/", "__")),
        )
    except Exception:
        api = HfApi()
        files = [f for f in api.list_repo_files(repo_id=repo_id, repo_type="dataset") if f.endswith(".parquet")]
        if not files:
            raise
        path_str = hf_hub_download(
            repo_id=repo_id,
            filename=sorted(files)[0],
            repo_type="dataset",
            local_dir=str(local_cache / repo_id.replace("/", "__")),
        )
    return Path(path_str)


def _iter_text_records(path: Path, *, max_chars: int = 12_000_000) -> list[str]:
    """Read raw text documents from ``.parquet``, ``.jsonl``, ``.jsonl.gz``, or ``.txt``."""
    suffix = path.suffix.lower()
    docs: list[str] = []
    total_chars = 0

    if suffix == ".parquet":
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        text_col = None
        for cand in ("text", "content", "document", "body"):
            if cand in pf.schema.names:
                text_col = cand
                break
        if text_col is None:
            text_col = pf.schema.names[0]
        for rg in range(pf.num_row_groups):
            col = pf.read_row_group(rg, columns=[text_col]).column(0)
            for item in col.to_pylist():
                if not item:
                    continue
                s = str(item)
                docs.append(s)
                total_chars += len(s)
                if total_chars >= max_chars:
                    return docs
        return docs

    if suffix == ".gz" or path.name.endswith(".jsonl.gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    s = str(obj.get("text") or obj.get("content") or obj.get("document") or "")
                except Exception:
                    s = line
                if s:
                    docs.append(s)
                    total_chars += len(s)
                    if total_chars >= max_chars:
                        break
        return docs

    if suffix == ".jsonl":
        with open(path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    s = str(obj.get("text") or obj.get("content") or obj.get("document") or "")
                except Exception:
                    s = line
                if s:
                    docs.append(s)
                    total_chars += len(s)
                    if total_chars >= max_chars:
                        break
        return docs

    # Plain text file: split on blank lines or read whole text
    raw = path.read_text(encoding="utf-8", errors="replace")[:max_chars]
    parts = [p.strip() for p in raw.split("\n\n") if p.strip()]
    return parts if len(parts) >= 4 else [raw]


def _tokenize_docs_bpe(
    docs: Sequence[str],
    *,
    tokenizer_name: str = "gpt2",
    max_tokens: int = 500_000,
) -> tuple[torch.Tensor, int, float]:
    """Encode raw text documents with ``tiktoken`` BPE (or bytes) -> ``(tokens, vocab_size, bytes_per_tok)``."""
    tok_key = tokenizer_name.strip().lower()
    total_bytes = 0
    ids: list[int] = []

    if tok_key in ("byte", "bytes", "utf8"):
        for d in docs:
            b = d.encode("utf-8", errors="ignore")
            total_bytes += len(b)
            ids.extend(b)
            ids.append(10)  # newline separator
            if len(ids) >= max_tokens:
                break
        ids = ids[:max_tokens]
        return torch.tensor(ids, dtype=torch.long), 256, max(1.0, total_bytes / max(len(ids), 1))

    import tiktoken

    enc = tiktoken.get_encoding(tok_key)
    eot = int(enc.eot_token)
    for d in docs:
        b_len = len(d.encode("utf-8", errors="ignore"))
        toks = enc.encode_ordinary(d)
        if not toks:
            continue
        ids.extend(toks)
        ids.append(eot)
        total_bytes += b_len
        if len(ids) >= max_tokens:
            break
    ids = ids[:max_tokens]
    bpt = float(total_bytes) / max(len(ids), 1)
    return torch.tensor(ids, dtype=torch.long), int(enc.n_vocab), bpt


def _load_pretokenized_shard(path: Path, *, max_tokens: int) -> tuple[torch.Tensor, int, float]:
    """Load pre-tokenized ``.bin`` (incl. NanoChat/modded-nanogpt headers), ``.npy``, or ``.pt``."""
    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(path, mmap_mode="r")[:max_tokens]
        t = torch.from_numpy(np.asarray(arr, dtype=np.int64))
        return t, max(256, int(t.max().item()) + 1), 3.8
    if suffix == ".pt":
        obj = torch.load(path, map_location="cpu", weights_only=True)
        t = (obj if isinstance(obj, torch.Tensor) else obj["tokens"]).reshape(-1)[:max_tokens].to(torch.long)
        return t, max(256, int(t.max().item()) + 1), 3.8
    if suffix == ".bin":
        with open(path, "rb") as f:
            hdr = f.read(1024)
            if len(hdr) >= 12:
                magic, version, n_toks = struct.unpack("<iii", hdr[:12])
                if magic in (_NANOGPT_MAGIC_V1, _NANOGPT_MAGIC_V2) and version in (1, 2) and n_toks > 0:
                    f.seek(1024)
                    count = min(int(max_tokens), int(n_toks))
                    raw = np.fromfile(f, dtype=np.uint16, count=count)
                    t = torch.from_numpy(raw.astype(np.int64))
                    return t, max(50257, int(t.max().item()) + 1), 3.9
        raw = np.fromfile(path, dtype=np.uint16, count=max_tokens)
        t = torch.from_numpy(raw.astype(np.int64))
        return t, max(256, int(t.max().item()) + 1), 3.9
    raise ValueError(f"Not a pretokenized shard: {path}")


class RealTextShardBenchmark:
    """Real pretraining text / BPE shard benchmark with persistent corpus KB & rare-entity recall."""

    def __init__(
        self,
        path: str | Path,
        *,
        seq_len: int = 128,
        tokenizer: str = "gpt2",
        max_tokens: int = 400_000,
        val_fraction: float = 0.1,
        compact_vocab: bool = False,
        rare_quantile: float = 0.25,
    ) -> None:
        self.path = Path(path)
        self.seq_len = int(seq_len)
        self.tokenizer_name = str(tokenizer)

        if self.path.suffix.lower() in (".bin", ".npy", ".pt"):
            tokens, raw_vocab, bpt = _load_pretokenized_shard(self.path, max_tokens=max_tokens)
        else:
            docs = _iter_text_records(self.path, max_chars=max_tokens * 6)
            tokens, raw_vocab, bpt = _tokenize_docs_bpe(docs, tokenizer_name=tokenizer, max_tokens=max_tokens)

        if len(tokens) < self.seq_len * 8:
            raise ValueError(f"Shard {self.path} has only {len(tokens)} tokens; need at least {self.seq_len * 8}")

        if compact_vocab:
            uniq, inv = torch.unique(tokens, return_inverse=True)
            tokens = inv.to(torch.long)
            raw_vocab = int(uniq.numel())

        self.bytes_per_token = float(bpt)
        self._vocab_size = int(raw_vocab)

        split = int(len(tokens) * (1.0 - float(val_fraction)))
        split = max(self.seq_len * 4, min(len(tokens) - self.seq_len * 2, split))
        self.train_tokens = tokens[:split]
        self.val_tokens = tokens[split:]

        # Build long-tail / rare-token set from training frequencies so we can evaluate rare-entity recall!
        counts = Counter(self.train_tokens.tolist())
        if counts:
            sorted_freq = sorted(counts.values())
            cutoff_idx = max(0, min(len(sorted_freq) - 1, int(len(sorted_freq) * float(rare_quantile))))
            rare_max_count = max(3, sorted_freq[cutoff_idx])
            rare_ids = [tid for tid, c in counts.items() if c <= rare_max_count]
            # Also treat unseen-in-train tokens (appearing in val + val-corpus prefix) as rare entities!
            self._rare_max_count = int(rare_max_count)
            self._train_counts = counts
            self._rare_table = torch.zeros(self.vocab_size, dtype=torch.bool)
            for tid in range(self.vocab_size):
                if counts.get(tid, 0) <= rare_max_count:
                    self._rare_table[tid] = True
            self.num_rare_vocab = len(rare_ids)
        else:
            self._rare_max_count = 3
            self._train_counts = Counter()
            self._rare_table = torch.ones(self.vocab_size, dtype=torch.bool)
            self.num_rare_vocab = self.vocab_size

    @property
    def vocab_size(self) -> int:
        return ((self._vocab_size + 63) // 64) * 64

    def rare_token_mask(self, targets: torch.Tensor) -> torch.Tensor:
        """Boolean mask marking long-tail / rare entity target tokens."""
        tbl = self._rare_table.to(device=targets.device)
        safe = targets.clamp(0, tbl.shape[0] - 1)
        return (targets >= 0) & tbl[safe]

    def corpus_echo_mask(self, targets: torch.Tensor, corpus_chunks: torch.Tensor) -> torch.Tensor:
        """Rare tokens in ``targets`` that actually appeared inside the causal ingested ``corpus_chunks``."""
        in_corpus = torch.zeros(self.vocab_size, dtype=torch.bool, device=targets.device)
        if corpus_chunks.numel() > 0:
            c_safe = corpus_chunks.to(targets.device).clamp(0, self.vocab_size - 1)
            in_corpus.scatter_(0, c_safe.reshape(-1), True)
        rare_m = self.rare_token_mask(targets)
        safe = targets.clamp(0, self.vocab_size - 1)
        return rare_m & in_corpus[safe]

    def nll_to_bpb(self, nll_nats: float) -> float:
        """Convert nat-per-token cross-entropy into tokenizer-agnostic Bits-per-Byte (BPB)."""
        return float(nll_nats) / (math.log(2.0) * max(self.bytes_per_token, 1e-6))

    def build_corpus_chunks(
        self,
        split: str,
        num_chunks: int,
        *,
        stride: int | None = None,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        """Slice deterministic non-overlapping (or strided) chunks ``(N, seq_len)`` for persistent rolling KB."""
        stream = self.train_tokens if split == "train" else self.val_tokens
        t_len = self.seq_len
        step = t_len if stride is None else max(1, int(stride))
        max_start = max(0, len(stream) - t_len)
        starts = list(range(0, max_start + 1, step))
        if not starts:
            starts = [0]
        if len(starts) > num_chunks:
            # Uniformly span the entire split so the persistent KB covers the whole document stream!
            lin = np.linspace(0, len(starts) - 1, num=int(num_chunks), dtype=np.int64)
            starts = [starts[int(i)] for i in lin]
        chunks = [stream[s : s + t_len] for s in starts]
        return torch.stack(chunks, dim=0).to(device)

    def sample_batch(
        self,
        split: str,
        batch_size: int,
        rng: random.Random,
        *,
        device: torch.device | str = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(prev_chunk [B, T], input_ids [B, T], targets [B, T])`` for strictly causal LM."""
        stream = self.train_tokens if split == "train" else self.val_tokens
        t_len = self.seq_len
        max_start = max(0, len(stream) - (2 * t_len + 1))
        prev_list: list[torch.Tensor] = []
        inp_list: list[torch.Tensor] = []
        tgt_list: list[torch.Tensor] = []
        for _ in range(batch_size):
            st = rng.randint(0, max_start)
            prev_list.append(stream[st : st + t_len])
            inp_list.append(stream[st + t_len : st + 2 * t_len])
            tgt_list.append(stream[st + t_len + 1 : st + 2 * t_len + 1])
        return (
            torch.stack(prev_list, dim=0).to(device),
            torch.stack(inp_list, dim=0).to(device),
            torch.stack(tgt_list, dim=0).to(device),
        )

    def sample_multichunk_batch(
        self,
        split: str,
        batch_size: int,
        num_chunks: int,
        rng: random.Random,
        *,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        """Sample contiguous multi-chunk sequences ``(B, C, T)`` for reverse-causal suffix hindsight warmup."""
        stream = self.train_tokens if split == "train" else self.val_tokens
        t_len = self.seq_len
        c_cnt = max(2, int(num_chunks))
        total_span = c_cnt * t_len
        max_start = max(0, len(stream) - total_span)
        seqs: list[torch.Tensor] = []
        for _ in range(batch_size):
            st = rng.randint(0, max_start)
            seqs.append(stream[st : st + total_span].view(c_cnt, t_len))
        return torch.stack(seqs, dim=0).to(device)

    def summary(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "tokenizer": self.tokenizer_name,
            "vocab_size": self.vocab_size,
            "train_tokens": int(self.train_tokens.numel()),
            "val_tokens": int(self.val_tokens.numel()),
            "seq_len": self.seq_len,
            "bytes_per_token": round(self.bytes_per_token, 3),
            "rare_max_count": self._rare_max_count,
        }
