"""LLM open in locale (o su Colab): punteggi delle etichette e testo della spiegazione."""

import numpy as np
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

LLM_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
GB = 1024**3


def batches(lengths: list[int], max_tokens: int) -> list[list[int]]:
    """Raggruppa i prompt per lunghezza, senza superare max_tokens per gruppo (padding incluso).

    Prompt simili insieme sprecano meno padding, e un tetto in token tiene stabile la memoria
    qualunque sia il numero di esempi.
    """
    groups, current = [], []
    for i in sorted(range(len(lengths)), key=lengths.__getitem__):
        # In ordine crescente l'ultimo entrato è il più lungo, e il padding arriva a lui.
        if current and lengths[i] * (len(current) + 1) > max_tokens:
            groups.append(current)
            current = []
        current.append(i)
    return groups + [current] if current else groups


class LLM:
    def __init__(self, model_name: str = LLM_MODEL, four_bit: bool | None = None):
        if not torch.cuda.is_available():
            raise RuntimeError("Serve una GPU NVIDIA: su Colab scegli un runtime con GPU T4.")
        if four_bit is None:  # sotto i 10 GB di memoria video il modello intero non ci sta
            four_bit = torch.cuda.get_device_properties(0).total_memory < 10 * GB

        self.model_name = model_name
        self.four_bit = four_bit
        self.max_batch_tokens = 2048 if four_bit else 16384
        if four_bit:
            # Oltre la memoria video Windows usa la RAM, e tutto rallenta di decine di volte.
            # Con un tetto PyTorch riusa la memoria che ha già invece di chiederne altra.
            torch.cuda.set_per_process_memory_fraction(0.85)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        if four_bit:
            options = {
                "device_map": {"": 0},
                "quantization_config": BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                ),
            }
        else:
            options = {}
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16, **options)
        self.model = (model if four_bit else model.to("cuda")).eval()
        if four_bit:
            torch.cuda.empty_cache()  # restituisce lo spazio usato per caricare e comprimere

    def _render(self, messages: list[dict]) -> str:
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def _first_tokens(self, words: tuple[str, ...]) -> list[int]:
        tokens = [self.tokenizer.encode(word, add_special_tokens=False)[0] for word in words]
        if len(set(tokens)) != len(words):
            raise ValueError(f"Le etichette {words} iniziano con lo stesso token")
        return tokens

    @torch.inference_mode()
    def classify(self, prompts: list[list[dict]], words: tuple[str, ...]) -> np.ndarray:
        """Probabilità di ogni etichetta, una riga per prompt.

        Confronta i punteggi del primo token di ogni etichetta invece di generare testo: è
        deterministico, veloce e il modello non può rispondere fuori dalle etichette previste.
        """
        label_tokens = self._first_tokens(words)
        rendered = [self._render(messages) for messages in prompts]
        encoded = self.tokenizer(rendered, add_special_tokens=False)["input_ids"]
        groups = batches([len(tokens) for tokens in encoded], self.max_batch_tokens)
        result = np.zeros((len(prompts), len(words)))
        for rows in tqdm(groups, desc="LLM", disable=len(groups) < 10):
            batch = self.tokenizer.pad(
                {"input_ids": [encoded[i] for i in rows]}, return_tensors="pt"
            ).to(self.model.device)
            logits = self.model(**batch, logits_to_keep=1, use_cache=False).logits[:, -1]
            result[rows] = logits[:, label_tokens].double().softmax(dim=-1).cpu().numpy()
        return result

    @torch.inference_mode()
    def write(self, messages: list[dict], max_new_tokens: int = 220) -> str:
        batch = self.tokenizer(
            self._render(messages), return_tensors="pt", add_special_tokens=False
        ).to(self.model.device)
        output = self.model.generate(
            **batch,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
        )
        answer = output[0, batch["input_ids"].shape[1] :]
        return self.tokenizer.decode(answer, skip_special_tokens=True).strip()
