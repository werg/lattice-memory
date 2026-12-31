"""Knowledge-externalization benchmark suites (offline multi-domain + real-text LM shards).

Task Suite A (``MultiDomainBenchmark`` — works 100% offline):
- Generates structured multi-domain facts across:
    * Domain A (``science``): fictional scientific entities, physical constants, and reactions,
    * Domain B (``api``): fictional API specs, endpoints, error codes, and auth policies,
    * Domain C (``multihop``): 2-hop entity -> guild/lab -> protocol/region relationships.
- Compositional syllable+digit entity naming (100k+ unique entities from ~80 tokens -> zero ``<unk>``
  on brand-new hot-swapped facts!).
- Strict train/eval query-form separation:
    * Source documents state facts in canonical Prose Style 1,
    * Exact-form queries match the primary training query phrasing,
    * Held-out paraphrased queries use unseen syntactic templates & word orders (breaking surface
      n-gram hashing like Engram while rewarding semantic contextual routing in NanoLattice!),
    * Zero-retrain Hot-Swap, Seesaw adaptation, and Expert A / Expert B merge splits use completely
      disjoint entities never seen during backbone pretraining.

Task Suite B (``TextShardBenchmark`` — optional ``--text-file``):
- Loads any plain-text file (e.g. FineWeb / ClimbMix / WikiText export) or pre-tokenized
  ``.npy`` / ``.bin`` / ``.pt`` token shard for causal chunk-level LM perplexity comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
import re
from typing import Sequence

import numpy as np
import torch

__all__ = [
    "BenchTokenizer",
    "FactItem",
    "MultiDomainBenchmark",
    "TextShardBenchmark",
]

_PAD_TOKEN = "<pad>"
_BOS_TOKEN = "<bos>"
_EOS_TOKEN = "<eos>"
_UNK_TOKEN = "<unk>"

_SYLLABLES_A = [
    "val", "zeph", "kal", "mir", "sor", "tel", "vor", "nex",
    "lum", "cor", "drak", "fen", "gal", "hel", "ion", "jor",
    "kyn", "lor", "mar", "nor", "orb", "pax", "pyr", "qel",
    "rav", "syl", "tor", "ulv", "vex", "wyr", "xan", "zel",
]
_SYLLABLES_B = [
    "dor", "ium", "tar", "lon", "vek", "ris", "mos", "nid",
    "pex", "quor", "ran", "sel", "tik", "urn", "vas", "wen",
    "xil", "yor", "zan", "bar", "cen", "dul", "far", "gom",
    "hax", "ivon", "juk", "kel", "lim", "nar", "oth", "pul",
]

_GUILD_NAMES = [
    "atlas", "boreal", "cygnus", "delphi", "equinox", "foundry",
    "graviton", "horizon", "isomer", "janus", "kepler", "lattice",
    "meridian", "nimbus", "obsidian", "prism", "quasar", "solstice",
]

# Property definitions per domain:
# (canonical_prop, synonym_a, synonym_b, value_pool_tokens)
_SCIENCE_PROPS: list[tuple[str, str, str, list[str]]] = [
    ("boiling point", "boil temp", "vapor threshold", [f"{v} K" for v in range(310, 950, 5)]),
    ("melting point", "melt temp", "fusion threshold", [f"{v} K" for v in range(120, 620, 4)]),
    ("catalyst", "reaction agent", "active promoter", [f"cat_{a} {b}" for a in ("ni", "pd", "pt", "rh", "ru", "ir", "cu", "co") for b in ("alpha", "beta", "gamma", "delta", "oxide", "nitride", "salt", "mesh")]),
    ("product", "yield compound", "output species", [f"prod_{a} {b}" for a in ("ox", "hy", "ni", "su", "ca", "si", "bo", "ph") for b in ("mono", "di", "tri", "tetra", "penta", "hexa", "ring", "chain")]),
]

_API_PROPS: list[tuple[str, str, str, list[str]]] = [
    ("endpoint", "route path", "service uri", [f"/v{v}/{op}" for v in (1, 2, 3, 4) for op in ("sync", "query", "commit", "batch", "stream", "verify", "index", "flush", "merge", "trace", "audit", "probe", "lease", "shard", "replay", "status")]),
    ("error code", "fault code", "failure status", [f"err_{c} {tag}" for c in ("401", "403", "409", "412", "422", "429", "502", "503") for tag in ("token", "quota", "lock", "stale", "range", "parse", "route", "timeout")]),
    ("auth header", "token header", "credential key", [f"x_{a} {b}" for a in ("sig", "key", "jwt", "mac", "sec", "tok", "app", "org") for b in ("v1", "v2", "v3", "v4", "ed25519", "hmac", "mtls", "oidc")]),
    ("rate limit", "quota cap", "burst ceiling", [f"{r} rps" for r in range(20, 660, 10)]),
]

_MULTIHOP_PROPS: list[tuple[str, str, str, list[str]]] = [
    ("protocol", "wire spec", "transport mode", [f"proto_{a} {b}" for a in ("grpc", "quic", "rdma", "ipc", "ws", "h3", "sctp", "mesh") for b in ("fast", "strict", "dual", "sync", "async", "bulk", "safe", "zero")]),
    ("region", "host zone", "cluster site", [f"zone_{a} {b}" for a in ("us", "eu", "ap", "ca", "uk", "jp", "sg", "ch") for b in ("east", "west", "north", "south", "core", "edge", "hub", "vault")]),
    ("cipher", "crypto suite", "seal algorithm", [f"ciph_{a} {b}" for a in ("aes", "chacha", "ascon", "kyber", "blake", "sha3", "argon", "x25519") for b in ("128", "192", "256", "512", "gcm", "siv", "poly", "kem")]),
    ("schedule", "cadence policy", "sync interval", [f"every {n}m" for n in range(5, 325, 5)]),
]


class BenchTokenizer:
    """Fast deterministic whitespace/punctuation tokenizer with zero-OOV compositional vocab."""

    def __init__(self, vocab: Sequence[str] | None = None) -> None:
        self.id_to_tok: list[str] = [_PAD_TOKEN, _BOS_TOKEN, _EOS_TOKEN, _UNK_TOKEN]
        self.tok_to_id: dict[str, int] = {t: i for i, t in enumerate(self.id_to_tok)}
        if vocab is not None:
            for tok in vocab:
                self.add_token(tok)

    @property
    def pad_id(self) -> int:
        return 0

    @property
    def bos_id(self) -> int:
        return 1

    @property
    def eos_id(self) -> int:
        return 2

    @property
    def unk_id(self) -> int:
        return 3

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_tok)

    def add_token(self, tok: str) -> int:
        if tok not in self.tok_to_id:
            self.tok_to_id[tok] = len(self.id_to_tok)
            self.id_to_tok.append(tok)
        return self.tok_to_id[tok]

    def tokenize(self, text: str) -> list[str]:
        return re.findall(r"[A-Za-z0-9_/]+|=>|::|->|[|:,.;?\[\]()\-]", text)

    def fit_texts(self, texts: Sequence[str]) -> None:
        for txt in texts:
            for tok in self.tokenize(txt):
                self.add_token(tok)

    def encode(self, text: str, *, add_bos: bool = True, add_eos: bool = False) -> list[int]:
        ids: list[int] = [self.bos_id] if add_bos else []
        for tok in self.tokenize(text):
            ids.append(self.tok_to_id.get(tok, self.unk_id))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        toks = [
            self.id_to_tok[i]
            for i in ids
            if 0 <= i < len(self.id_to_tok) and i not in (self.pad_id, self.bos_id, self.eos_id)
        ]
        return " ".join(toks)


@dataclass(frozen=True)
class FactItem:
    """One structured multi-domain fact with canonical source prose and separated query surface forms."""

    fact_id: int
    domain: str  # "science" | "api" | "multihop"
    entity: str  # e.g. "val dor 4 2"
    prop_canonical: str
    prop_syn_a: str
    prop_syn_b: str
    answer: str  # 2-token answer value
    bridge_entity: str | None = None  # intermediate hop entity for Domain C ("multihop")

    def source_document(self) -> str:
        """Prose Style 1: Canonical factual record written into the external KB."""
        if self.domain == "multihop" and self.bridge_entity is not None:
            return (
                f"doc | {self.domain} | entity : {self.entity} | link : {self.bridge_entity} | "
                f"prop : {self.prop_canonical} | val : {self.answer} ."
            )
        return (
            f"doc | {self.domain} | entity : {self.entity} | "
            f"prop : {self.prop_canonical} | val : {self.answer} ."
        )

    def exact_query_prompt(self) -> str:
        """Exact-form query matching primary training phrasing."""
        return f"ask | {self.domain} | entity : {self.entity} | prop : {self.prop_canonical} | ans :"

    def train_paraphrase_prompts(self) -> tuple[str, str, str]:
        """Training-only paraphrase templates (teach semantic synonym equivalence)."""
        return (
            f"query {self.domain} : what is the {self.prop_canonical} of {self.entity} ? =>",
            f"for {self.domain} , report the {self.prop_syn_a} of {self.entity} :",
            f"state {self.prop_syn_b} for {self.entity} in {self.domain} =>",
        )

    def eval_paraphrase_prompts(self) -> tuple[str, str, str]:
        """Held-out evaluation paraphrase templates (unseen word order & n-grams over trained vocab)."""
        return (
            f"for {self.entity} , state the {self.prop_syn_a} in {self.domain} :",
            f"in {self.domain} , what is {self.entity} {self.prop_syn_b} ? =>",
            f"report for {self.entity} the {self.prop_canonical} =>",
        )


class MultiDomainBenchmark:
    """Offline Multi-Domain Fact & Procedure Benchmark with strict train/eval query separation."""

    def __init__(
        self,
        *,
        n_train_facts: int = 240,
        n_hotswap_facts: int = 96,
        n_seesaw_facts: int = 64,
        n_expert_facts: int = 96,
        seed: int = 42,
    ) -> None:
        self.seed = int(seed)
        rng = random.Random(self.seed)

        # Build a large pool of unique compositional entities (scales seamlessly to 1M+ facts!)
        total_needed = int(n_train_facts) + int(n_hotswap_facts) + int(n_seesaw_facts) + 2 * int(n_expert_facts)
        if total_needed <= 90_000:
            all_entities = [
                f"{sa} {sb} {d1} {d2}"
                for sa in _SYLLABLES_A
                for sb in _SYLLABLES_B
                for d1 in range(10)
                for d2 in range(10)
            ]
        else:
            all_entities = [
                f"{sa} {sb} {d1} {d2} {d3}"
                for sa in _SYLLABLES_A
                for sb in _SYLLABLES_B
                for d1 in range(10)
                for d2 in range(10)
                for d3 in range(10)
            ]
        rng.shuffle(all_entities)
        cursor = 0
        fact_counter = 0

        def make_fact(domain: str, ent: str) -> FactItem:
            nonlocal fact_counter
            if domain == "science":
                prop, syn_a, syn_b, pool = rng.choice(_SCIENCE_PROPS)
                bridge = None
            elif domain == "api":
                prop, syn_a, syn_b, pool = rng.choice(_API_PROPS)
                bridge = None
            else:
                prop, syn_a, syn_b, pool = rng.choice(_MULTIHOP_PROPS)
                bridge = f"guild_{rng.choice(_GUILD_NAMES)} {rng.randint(1, 9)}"
            ans = rng.choice(pool)
            fid = fact_counter
            fact_counter += 1
            return FactItem(
                fact_id=fid,
                domain=domain,
                entity=ent,
                prop_canonical=prop,
                prop_syn_a=syn_a,
                prop_syn_b=syn_b,
                answer=ans,
                bridge_entity=bridge,
            )

        def make_balanced_split(n: int, domains: Sequence[str] = ("science", "api", "multihop")) -> list[FactItem]:
            nonlocal cursor
            items: list[FactItem] = []
            for i in range(n):
                dom = domains[i % len(domains)]
                ent = all_entities[cursor]
                cursor += 1
                items.append(make_fact(dom, ent))
            return items

        self.train_facts: list[FactItem] = make_balanced_split(n_train_facts)
        self.hotswap_facts: list[FactItem] = make_balanced_split(n_hotswap_facts)
        self.seesaw_facts: list[FactItem] = make_balanced_split(n_seesaw_facts)
        self.expert_a_facts: list[FactItem] = make_balanced_split(n_expert_facts, domains=("science",))
        self.expert_b_facts: list[FactItem] = make_balanced_split(n_expert_facts, domains=("api",))

        # Fit deterministic tokenizer over ALL tokens across all splits & templates (zero OOV!)
        self.tokenizer = BenchTokenizer()
        all_splits = (
            self.train_facts
            + self.hotswap_facts
            + self.seesaw_facts
            + self.expert_a_facts
            + self.expert_b_facts
        )
        vocab_texts: list[str] = []
        for f in all_splits:
            vocab_texts.append(f.source_document())
            vocab_texts.append(f.exact_query_prompt() + " " + f.answer)
            for p in f.train_paraphrase_prompts():
                vocab_texts.append(p + " " + f.answer)
            for p in f.eval_paraphrase_prompts():
                vocab_texts.append(p + " " + f.answer)
        self.tokenizer.fit_texts(vocab_texts)
        self._val_tok_id = self.tokenizer.tok_to_id["val"]
        self._colon_tok_id = self.tokenizer.tok_to_id[":"]

    @property
    def vocab_size(self) -> int:
        # Round up to multiple of 64 for clean tensor core alignment
        v = self.tokenizer.vocab_size
        return ((v + 63) // 64) * 64

    def encode_documents(
        self, facts: Sequence[FactItem], *, device: torch.device | str = "cpu"
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode source documents -> ``(doc_ids [N, T], cue_pos [N], end_pos [N])``.

        ``cue_pos`` is automatically found from the raw token sequence (the ``:`` after ``val``),
        and ``end_pos`` is the final non-pad token — strictly deterministic from raw text!
        """
        seqs: list[list[int]] = []
        cues: list[int] = []
        ends: list[int] = []
        for f in facts:
            ids = self.tokenizer.encode(f.source_document(), add_bos=True, add_eos=True)
            cue_idx = max(1, int(len(ids) * 0.65))
            for idx in range(len(ids) - 1):
                if ids[idx] == self._val_tok_id and ids[idx + 1] == self._colon_tok_id:
                    cue_idx = idx + 1
                    break
            seqs.append(ids)
            cues.append(cue_idx)
            ends.append(len(ids) - 1)

        max_len = max(len(s) for s in seqs)
        pad = self.tokenizer.pad_id
        doc_t = torch.full((len(seqs), max_len), pad, dtype=torch.long)
        for i, s in enumerate(seqs):
            doc_t[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        return (
            doc_t.to(device),
            torch.tensor(cues, dtype=torch.long, device=device),
            torch.tensor(ends, dtype=torch.long, device=device),
        )

    def encode_lm_documents(
        self, facts: Sequence[FactItem], *, device: torch.device | str = "cpu"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Next-token LM batch over source documents (for fair baseline training on source prose)."""
        seqs = [self.tokenizer.encode(f.source_document(), add_bos=True, add_eos=True) for f in facts]
        max_len = max(len(s) for s in seqs)
        pad = self.tokenizer.pad_id
        inp = torch.full((len(seqs), max_len - 1), pad, dtype=torch.long)
        tgt = torch.full((len(seqs), max_len - 1), -100, dtype=torch.long)
        for i, s in enumerate(seqs):
            n = len(s) - 1
            inp[i, :n] = torch.tensor(s[:-1], dtype=torch.long)
            tgt[i, :n] = torch.tensor(s[1:], dtype=torch.long)
        return inp.to(device), tgt.to(device)

    def encode_queries(
        self,
        facts: Sequence[FactItem],
        *,
        style: str = "exact",  # "exact" | "train_mix" | "train_paraphrase" | "paraphrase_eval"
        rng: random.Random | None = None,
        device: torch.device | str = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode query + answer pairs -> ``(input_ids [N, T], targets [N, T])`` (targets masked to answer tokens)."""
        r = rng if rng is not None else random.Random(self.seed + 7)
        seqs: list[list[int]] = []
        prompt_lens: list[int] = []
        for idx, f in enumerate(facts):
            if style == "exact":
                prompt = f.exact_query_prompt()
            elif style == "train_paraphrase":
                cands = f.train_paraphrase_prompts()
                prompt = cands[idx % len(cands)]
            elif style == "train_mix":
                if r.random() < 0.45:
                    prompt = f.exact_query_prompt()
                else:
                    prompt = r.choice(f.train_paraphrase_prompts())
            elif style == "paraphrase_eval":
                cands = f.eval_paraphrase_prompts()
                prompt = cands[idx % len(cands)]
            else:
                raise ValueError(f"Unsupported query style: {style!r}")

            p_ids = self.tokenizer.encode(prompt, add_bos=True, add_eos=False)
            a_ids = self.tokenizer.encode(f.answer, add_bos=False, add_eos=True)
            seqs.append(p_ids + a_ids)
            prompt_lens.append(len(p_ids))

        max_len = max(len(s) for s in seqs)
        pad = self.tokenizer.pad_id
        inp = torch.full((len(seqs), max_len - 1), pad, dtype=torch.long)
        tgt = torch.full((len(seqs), max_len - 1), -100, dtype=torch.long)
        for i, (s, plen) in enumerate(zip(seqs, prompt_lens)):
            n = len(s) - 1
            inp[i, :n] = torch.tensor(s[:-1], dtype=torch.long)
            # Answer tokens start at index plen in s -> predicted from position plen - 1 in inp
            ans_start = max(0, plen - 1)
            tgt[i, ans_start:n] = torch.tensor(s[ans_start + 1 :], dtype=torch.long)
        return inp.to(device), tgt.to(device)


class TextShardBenchmark:
    """Task Suite B: Real-text / token-shard causal LM mode (FineWeb / ClimbMix / WikiText)."""

    def __init__(
        self,
        path: str | Path,
        *,
        seq_len: int = 128,
        max_tokens: int = 250_000,
        val_fraction: float = 0.1,
    ) -> None:
        self.path = Path(path)
        self.seq_len = int(seq_len)
        tokens = self._load_tokens(self.path, max_tokens=max_tokens)
        if len(tokens) < self.seq_len * 8:
            raise ValueError(f"Text shard {self.path} has only {len(tokens)} tokens; need at least {self.seq_len * 8}")

        split = int(len(tokens) * (1.0 - float(val_fraction)))
        split = max(self.seq_len * 4, min(len(tokens) - self.seq_len * 2, split))
        self.train_tokens = tokens[:split]
        self.val_tokens = tokens[split:]
        self._vocab_size = int(max(256, int(tokens.max().item()) + 1))

    @property
    def vocab_size(self) -> int:
        return ((self._vocab_size + 63) // 64) * 64

    @staticmethod
    def _load_tokens(path: Path, *, max_tokens: int) -> torch.Tensor:
        suffix = path.suffix.lower()
        if suffix == ".npy":
            arr = np.load(path, mmap_mode="r")[:max_tokens]
            return torch.from_numpy(np.asarray(arr, dtype=np.int64))
        if suffix == ".bin":
            raw = np.fromfile(path, dtype=np.uint16, count=max_tokens)
            return torch.from_numpy(raw.astype(np.int64))
        if suffix == ".pt":
            obj = torch.load(path, map_location="cpu", weights_only=True)
            t = obj if isinstance(obj, torch.Tensor) else obj["tokens"]
            return t.reshape(-1)[:max_tokens].to(torch.long)
        # Plain text -> UTF-8 byte-level tokens (universal, zero external tokenizer dependencies!)
        raw_bytes = path.read_bytes()[:max_tokens]
        return torch.tensor(list(raw_bytes), dtype=torch.long)

    def sample_corpus_chunks(
        self,
        split: str,
        num_chunks: int,
        rng: random.Random,
        *,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        """Sample ``num_chunks`` raw text chunks ``(N, seq_len)`` for persistent corpus KB writes."""
        stream = self.train_tokens if split == "train" else self.val_tokens
        t_len = self.seq_len
        max_start = max(0, len(stream) - t_len - 1)
        chunks = [stream[rng.randint(0, max_start) :][0:t_len] for _ in range(max(1, int(num_chunks)))]
        return torch.stack(chunks, dim=0).to(device)

    def sample_batch(
        self,
        split: str,
        batch_size: int,
        rng: random.Random,
        *,
        device: torch.device | str = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(prev_chunk [B, T], input_ids [B, T], targets [B, T])`` for strictly causal chunk KB writes."""
        stream = self.train_tokens if split == "train" else self.val_tokens
        t_len = self.seq_len
        max_start = len(stream) - (2 * t_len + 1)
        prev_list: list[torch.Tensor] = []
        inp_list: list[torch.Tensor] = []
        tgt_list: list[torch.Tensor] = []
        for _ in range(batch_size):
            st = rng.randint(0, max(0, max_start))
            prev_list.append(stream[st : st + t_len])
            inp_list.append(stream[st + t_len : st + 2 * t_len])
            tgt_list.append(stream[st + t_len + 1 : st + 2 * t_len + 1])
        return (
            torch.stack(prev_list, dim=0).to(device),
            torch.stack(inp_list, dim=0).to(device),
            torch.stack(tgt_list, dim=0).to(device),
        )
