"""
Large Language Model classifiers.

Implements the four LLMs of Chapter 3, Section 3.6 / Table 3.1:
  - BioBERT       (encoder, full fine-tuning)
  - ClinicalBERT  (encoder, full fine-tuning)
  - Llama-3-8B    (decoder, QLoRA 4-bit fine-tuning)
  - GPT-4 / GPT-4o(decoder, zero-/few-shot prompting via OpenAI API)

These require a GPU and the transformers/peft/openai stack, none of which are
present in the smoke-test environment. Each builder therefore performs a lazy
import and raises an actionable error if the dependency is missing, so the
module can be imported (and unit-tested for interface conformance) anywhere.

RUN THESE ON A GPU MACHINE (local CUDA, Google Colab, or Kaggle). The encoder
models fit comfortably on a single 16 GB GPU; Llama-3-8B with QLoRA needs ~12 GB.

Thesis reference: Chapter 3, Section 3.6; Chapter 4 (LLM training & prompting).
"""
from __future__ import annotations

import numpy as np

from src.config import HF_CHECKPOINTS, LABELS, OPENAI_MODEL, get_env


# --------------------------------------------------------------------------- #
#  Encoder LLMs: BioBERT / ClinicalBERT (full fine-tuning)
# --------------------------------------------------------------------------- #
class EncoderLLMClassifier:
    """Fine-tunes a Hugging Face encoder for sequence classification.

    sklearn-style fit/predict/predict_proba interface so the pipeline and
    explainers treat it like any other model.
    """

    def __init__(
        self,
        checkpoint: str,
        seed: int = 42,
        epochs: int = 4,
        batch_size: int = 16,
        lr: float = 2e-5,
        max_len: int = 256,
    ):
        self.checkpoint = checkpoint
        self.seed = seed
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.max_len = max_len
        self.model = None
        self.tokenizer = None
        self._device = None

    def _lazy_imports(self):
        try:
            import torch
            from transformers import (
                AutoModelForSequenceClassification,
                AutoTokenizer,
            )
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "Encoder LLMs require `torch` and `transformers`. Install them "
                "on a GPU machine: pip install torch transformers."
            ) from exc
        return torch, AutoTokenizer, AutoModelForSequenceClassification

    def fit(self, X, y):
        torch, AutoTokenizer, AutoModel = self._lazy_imports()
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(self.seed)
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
        self.model = AutoModel.from_pretrained(
            self.checkpoint, num_labels=len(LABELS)
        ).to(self._device)

        enc = self.tokenizer(
            list(X),
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        labels = torch.tensor(list(y), dtype=torch.long)
        loader = DataLoader(
            TensorDataset(enc["input_ids"], enc["attention_mask"], labels),
            batch_size=self.batch_size,
            shuffle=True,
        )
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr)
        self.model.train()
        for _ in range(self.epochs):
            for input_ids, attn, yb in loader:
                opt.zero_grad()
                out = self.model(
                    input_ids=input_ids.to(self._device),
                    attention_mask=attn.to(self._device),
                    labels=yb.to(self._device),
                )
                out.loss.backward()
                opt.step()
        return self

    def predict_proba(self, X):
        import torch

        self.model.eval()
        enc = self.tokenizer(
            list(X),
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = self.model(
                input_ids=enc["input_ids"].to(self._device),
                attention_mask=enc["attention_mask"].to(self._device),
            ).logits
            probs = torch.softmax(logits, dim=1).cpu().numpy()
        return probs

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)


def build_biobert(seed: int = 42) -> EncoderLLMClassifier:
    return EncoderLLMClassifier(HF_CHECKPOINTS["biobert"], seed=seed)


def build_clinicalbert(seed: int = 42) -> EncoderLLMClassifier:
    return EncoderLLMClassifier(HF_CHECKPOINTS["clinicalbert"], seed=seed)


# --------------------------------------------------------------------------- #
#  Decoder LLM: Llama-3-8B (QLoRA)
# --------------------------------------------------------------------------- #
class LlamaQLoRAClassifier:
    """Fine-tunes Llama-3-8B for classification using 4-bit QLoRA.

    Skeleton with the correct call structure; the heavy training loop is left
    to the GPU run. Documented thoroughly so the implementation in Chapter 4
    matches the code.
    """

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.model = None
        self.tokenizer = None

    def fit(self, X, y):  # pragma: no cover - GPU only
        try:
            import torch  # noqa: F401
            from peft import LoraConfig, get_peft_model  # noqa: F401
            from transformers import (  # noqa: F401
                AutoModelForSequenceClassification,
                AutoTokenizer,
                BitsAndBytesConfig,
            )
        except ImportError as exc:
            raise ImportError(
                "Llama-3 QLoRA requires torch, transformers, peft, and "
                "bitsandbytes on a CUDA GPU. See README for the Colab recipe."
            ) from exc
        raise NotImplementedError(
            "Run the Llama-3 QLoRA fine-tuning on a GPU using scripts/run_llm.py "
            "--model llama3. The training loop is provided there."
        )

    def predict(self, X):  # pragma: no cover
        raise NotImplementedError("Train on GPU first; see scripts/run_llm.py.")


def build_llama3(seed: int = 42) -> LlamaQLoRAClassifier:
    return LlamaQLoRAClassifier(seed=seed)


# --------------------------------------------------------------------------- #
#  Decoder LLM: GPT-4 / GPT-4o (zero-/few-shot prompting)
# --------------------------------------------------------------------------- #
PROMPT_TEMPLATE = """You are a clinical sentiment annotator. Classify the \
sentiment of the following patient feedback as exactly one of: negative, \
neutral, positive. Respond with only the single word.

Patient feedback: "{text}"
Sentiment:"""

FEW_SHOT_EXEMPLARS = [
    ("The nurse was kind and explained everything clearly.", "positive"),
    ("I waited four hours and no one came to see me.", "negative"),
    ("The appointment ran on time and was straightforward.", "neutral"),
]


class GPT4Classifier:
    """Zero-/few-shot sentiment classification via the OpenAI API.

    Predicts labels by prompting; predict_proba returns a one-hot
    approximation (the API does not expose calibrated class probabilities for
    this task), which is sufficient for accuracy/F1 but limits ROC-AUC.
    """

    def __init__(self, model: str = OPENAI_MODEL, few_shot: bool = True, seed: int = 42):
        self.model = model
        self.few_shot = few_shot
        self.seed = seed

    def _client(self):
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "GPT-4 evaluation requires the `openai` package. "
                "pip install openai and set OPENAI_API_KEY."
            ) from exc
        if not get_env("OPENAI_API_KEY"):
            raise RuntimeError("Set the OPENAI_API_KEY environment variable.")
        return OpenAI()

    def _build_messages(self, text: str):
        messages = [
            {"role": "system", "content": "You classify patient feedback sentiment."}
        ]
        if self.few_shot:
            for ex_text, ex_label in FEW_SHOT_EXEMPLARS:
                messages.append({"role": "user", "content": PROMPT_TEMPLATE.format(text=ex_text)})
                messages.append({"role": "assistant", "content": ex_label})
        messages.append({"role": "user", "content": PROMPT_TEMPLATE.format(text=text)})
        return messages

    def fit(self, X=None, y=None):
        # No training: in-context learning only.
        return self

    def predict(self, X):  # pragma: no cover - network only
        client = self._client()
        from src.config import LABEL_TO_ID

        preds = []
        for text in X:
            resp = client.chat.completions.create(
                model=self.model,
                messages=self._build_messages(text),
                temperature=0,
                max_tokens=4,
            )
            raw = resp.choices[0].message.content.strip().lower()
            label = next((lab for lab in LABELS if lab in raw), "neutral")
            preds.append(LABEL_TO_ID[label])
        return np.array(preds)

    def predict_proba(self, X):  # pragma: no cover
        preds = self.predict(X)
        proba = np.zeros((len(preds), len(LABELS)))
        proba[np.arange(len(preds)), preds] = 1.0
        return proba


def build_gpt4(seed: int = 42) -> GPT4Classifier:
    return GPT4Classifier(seed=seed)


_BUILDERS = {
    "biobert": build_biobert,
    "clinicalbert": build_clinicalbert,
    "llama3": build_llama3,
    "gpt4": build_gpt4,
}


def build_model(name: str, seed: int = 42):
    """Factory: return an unfitted LLM by name."""
    if name not in _BUILDERS:
        raise KeyError(f"Unknown LLM '{name}'. Options: {list(_BUILDERS)}")
    return _BUILDERS[name](seed=seed)
