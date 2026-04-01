"""Quantize base models to FP8 and strict 4-bit AWQ (W4A16) via llm-compressor."""

from __future__ import annotations

import importlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from engineroom.eval.dataset import load_extraction_cases


def quantize_checkpoint(
    *,
    model_id: str = "Qwen/Qwen3-4B",
    scheme: Literal["fp8", "awq"] = "fp8",
    output_dir: Path | None = None,
    calibration_dataset: Path = Path("eval/cases/extraction_500.jsonl"),
    num_calibration_samples: int = 128,
    max_seq_length: int = 512,
    device_map: str | None = None,
) -> dict[str, Any]:
    """Run real llm-compressor quantization targeting vLLM compressed-tensors format."""
    torch = importlib.import_module("torch")
    datasets_mod = importlib.import_module("datasets")
    llmcompressor_mod = importlib.import_module("llmcompressor")
    awq_mod = importlib.import_module("llmcompressor.modifiers.awq")
    quant_mod = importlib.import_module("llmcompressor.modifiers.quantization")
    transformers_mod = importlib.import_module("transformers")

    oneshot = llmcompressor_mod.oneshot
    awq_modifier_cls = awq_mod.AWQModifier
    quant_modifier_cls = quant_mod.QuantizationModifier
    dataset_cls = datasets_mod.Dataset
    auto_model_cls = transformers_mod.AutoModelForCausalLM
    auto_tok_cls = transformers_mod.AutoTokenizer

    slug = model_id.replace("/", "--")
    dest = output_dir or Path("checkpoints") / f"{slug}-{scheme}"
    dest.mkdir(parents=True, exist_ok=True)

    resolved_device_map = device_map
    if resolved_device_map is None:
        if scheme == "fp8" and (
            not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 9 * 1024**3
        ):
            resolved_device_map = "cpu"
        else:
            resolved_device_map = "auto"

    tokenizer: Any = auto_tok_cls.from_pretrained(model_id, trust_remote_code=False)
    model: Any = auto_model_cls.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map=resolved_device_map,
        trust_remote_code=False,
    )

    if scheme == "fp8":
        recipe: list[Any] = [
            quant_modifier_cls(
                targets="Linear",
                scheme="FP8_DYNAMIC",
                ignore=["lm_head"],
            )
        ]
        oneshot(
            model=model,
            recipe=recipe,
            output_dir=str(dest),
            save_compressed=True,
        )
    else:
        cases = load_extraction_cases(calibration_dataset, split="dev")[:num_calibration_samples]
        texts = [c.input for c in cases]
        ds = dataset_cls.from_dict({"text": texts})

        def _tokenize(batch: dict[str, list[str]]) -> dict[str, Any]:
            return dict(
                tokenizer(
                    batch["text"],
                    padding=False,
                    max_length=max_seq_length,
                    truncation=True,
                )
            )

        ds = ds.map(_tokenize, batched=True, remove_columns=["text"])
        recipe = [
            awq_modifier_cls(
                ignore=["lm_head"],
                scheme="W4A16",
                targets=["Linear"],
            ),
        ]
        oneshot(
            model=model,
            dataset=ds,
            recipe=recipe,
            max_seq_length=max_seq_length,
            num_calibration_samples=len(texts),
            output_dir=str(dest),
            save_compressed=True,
        )

    tokenizer.save_pretrained(str(dest))
    meta = {
        "model_id": model_id,
        "scheme": scheme,
        "output_dir": dest.as_posix(),
        "num_calibration_samples": num_calibration_samples if scheme == "awq" else 0,
        "created_at": datetime.now(UTC).isoformat(),
    }
    (dest / "quant_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
