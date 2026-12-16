"""PyTorch-free inference engine for FART using ONNX Runtime + Rust tokenizers + RDKit.

Serving requires NO PyTorch and NO HuggingFace Transformers, keeping the serving
Docker image slim and memory usage low while guaranteeing identical logits to the
fine-tuned ChemBERTa checkpoint (`tests/test_api.py::test_onnx_matches_pytorch`).
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from src.features import canonicalize_smiles, randomize_smiles


def resolve_model_dir(model_dir: str | Path = "models") -> Path:
    p = Path(model_dir)
    if (p / "serving" / "model.onnx").exists():
        return p / "serving"
    return p


def _load_tokenizer(tokenizer_path: Path, max_length: int, pad_id: int, pad_token: str):
    """Load tokenizer.json and configure truncation/padding across tokenizers 0.x and 1.0+."""
    tok = Tokenizer.from_file(str(tokenizer_path))
    if hasattr(tok, "enable_truncation"):
        tok.enable_truncation(max_length=max_length)
        tok.enable_padding(pad_id=pad_id, pad_token=pad_token)
        return tok
    # tokenizers >= 1.0 replaced enable_* mutators with Truncation/Padding properties + compile().
    from tokenizers import Padding, Truncation

    tok.truncation = Truncation(max_length=max_length)
    tok.padding = Padding(pad_id=pad_id, pad_token=pad_token)
    return tok.compile()


class Predictor:
    def __init__(self, model_dir: str | Path = "models"):
        d = resolve_model_dir(model_dir)
        self.model_dir = d
        with open(d / "config.json") as f:
            self.config = json.load(f)
        self.labels: list[str] = self.config["labels"]
        self.max_length: int = int(self.config.get("max_length", 256))
        self.pad_id: int = int(self.config.get("pad_token_id", 1))
        self.pad_token: str = str(self.config.get("pad_token", "<pad>"))

        self.tokenizer = _load_tokenizer(
            d / "tokenizer" / "tokenizer.json",
            max_length=self.max_length,
            pad_id=self.pad_id,
            pad_token=self.pad_token,
        )

        onnx_file = self.config.get("onnx_file", "model.onnx")
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(d / onnx_file), sess_options=opts, providers=["CPUExecutionProvider"]
        )

    def _encode_batch(self, smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray]:
        encs = self.tokenizer.encode_batch(smiles_list)
        input_ids = np.array([e.ids for e in encs], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        return input_ids, attention_mask

    def predict_proba(
        self, smiles_list: list[str], batch_size: int = 32, canonicalize: bool = True
    ) -> np.ndarray:
        if not smiles_list:
            return np.empty((0, len(self.labels)), dtype=np.float32)

        inputs: list[str] = []
        for s in smiles_list:
            if canonicalize:
                canon = canonicalize_smiles(s)
                if canon is None:
                    raise ValueError(f"Invalid SMILES string: {s!r}")
                inputs.append(canon)
            else:
                inputs.append(str(s).strip())

        all_probs: list[np.ndarray] = []
        for i in range(0, len(inputs), batch_size):
            batch = inputs[i : i + batch_size]
            input_ids, attention_mask = self._encode_batch(batch)
            logits = self.session.run(
                ["logits"],
                {"input_ids": input_ids, "attention_mask": attention_mask},
            )[0]
            logits = logits - logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            all_probs.append(exp / exp.sum(axis=1, keepdims=True))
        return np.vstack(all_probs)

    def predict(self, smiles: str, k: int = 5, ensemble_n: int = 0) -> dict:
        canon = canonicalize_smiles(smiles)
        if canon is None:
            raise ValueError(f"Invalid SMILES string: {smiles!r}")

        if ensemble_n > 1:
            variants = randomize_smiles(canon, n=ensemble_n)
            probs_mat = self.predict_proba(variants, batch_size=max(32, len(variants)), canonicalize=False)
            probs = probs_mat.mean(axis=0)
            votes = Counter(int(i) for i in probs_mat.argmax(axis=1))
            top_id, top_votes = votes.most_common(1)[0]
            consensus = top_votes == len(variants)
            vote_info = {
                "consensus": bool(consensus),
                "vote_count": int(top_votes),
                "ensemble_size": int(len(variants)),
            }
        else:
            probs = self.predict_proba([canon], canonicalize=False)[0]
            vote_info = {
                "consensus": True,
                "vote_count": 1,
                "ensemble_size": 1,
            }

        top_idx = np.argsort(-probs)[: min(k, len(self.labels))]
        ranked = [{"taste": self.labels[i], "score": round(float(probs[i]), 4)} for i in top_idx]
        prob_map = {self.labels[i]: round(float(probs[i]), 4) for i in range(len(self.labels))}
        return {
            "taste": ranked[0]["taste"],
            "confidence": ranked[0]["score"],
            "canonical_smiles": canon,
            "probabilities": prob_map,
            "top_k": ranked,
            **vote_info,
        }
