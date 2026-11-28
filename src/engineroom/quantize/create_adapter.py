"""Create standalone PEFT LoRA adapters, degraded canary adapter, and merged checkpoints."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _hash_dir(path: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(path.rglob("*")):
        if p.is_file() and p.name != "adapter_manifest.json":
            h.update(p.name.encode("utf-8"))
            h.update(p.read_bytes())
    return h.hexdigest()


def create_standin_adapters(
    *,
    base_model: str = "Qwen/Qwen3-4B",
    out_root: Path = Path("adapters"),
    rank: int = 16,
    lora_alpha: int = 32,
) -> dict[str, Any]:
    """Create deterministic standalone PEFT LoRA adapters (valid + bad-adapter-canary)."""
    import importlib

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    peft: Any = importlib.import_module("peft")
    LoraConfig = peft.LoraConfig
    TaskType = peft.TaskType
    get_peft_model = peft.get_peft_model

    out_root.mkdir(parents=True, exist_ok=True)
    tokenizer: Any = AutoTokenizer.from_pretrained(base_model, trust_remote_code=False)

    created: dict[str, Any] = {}
    for name, scale_b in [("regulatory-extract-v1", 0.0), ("bad-adapter-canary", 15.0)]:
        adapter_dir = out_root / name
        adapter_dir.mkdir(parents=True, exist_ok=True)
        model = AutoModelForCausalLM.from_pretrained(
            base_model, dtype=torch.bfloat16, device_map="cpu", trust_remote_code=False
        )
        cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=rank,
            lora_alpha=lora_alpha,
            lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        peft_model = get_peft_model(model, cfg)
        # Initialize LoRA B weights cleanly (near-zero preserves base parity; high-variance degrades)
        with torch.no_grad():
            for param_name, param in peft_model.named_parameters():
                if "lora_B" in param_name:
                    if scale_b == 0.0:
                        param.zero_()
                    else:
                        torch.manual_seed(42)
                        param.normal_(mean=0.0, std=scale_b)
        peft_model.save_pretrained(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))
        digest = _hash_dir(adapter_dir)
        manifest = {
            "name": name,
            "base_model": base_model,
            "rank": rank,
            "lora_alpha": lora_alpha,
            "sha256": digest,
            "role": "valid_canary" if scale_b == 0.0 else "bad_adapter_chaos",
            "created_at": datetime.now(UTC).isoformat(),
        }
        (adapter_dir / "adapter_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        created[name] = manifest
        del peft_model
        del model
    return created


def merge_adapter_weights(
    *,
    base_model: str = "Qwen/Qwen3-4B",
    adapter_dir: Path = Path("adapters/regulatory-extract-v1"),
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Merge a PEFT LoRA adapter into base weights for the AC3 adapter-vs-merged ablation."""
    import importlib

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    peft: Any = importlib.import_module("peft")
    PeftModel = peft.PeftModel

    dest = output_dir or Path("checkpoints") / f"{base_model.replace('/', '--')}-merged-lora"
    dest.mkdir(parents=True, exist_ok=True)
    tokenizer: Any = AutoTokenizer.from_pretrained(base_model, trust_remote_code=False)
    base = AutoModelForCausalLM.from_pretrained(
        base_model, dtype=torch.bfloat16, device_map="cpu", trust_remote_code=False
    )
    peft_model: Any = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(str(dest), safe_serialization=True)
    tokenizer.save_pretrained(str(dest))
    meta = {
        "base_model": base_model,
        "adapter_dir": adapter_dir.as_posix(),
        "output_dir": dest.as_posix(),
        "created_at": datetime.now(UTC).isoformat(),
    }
    (dest / "merged_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
