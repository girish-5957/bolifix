"""Opt-in local Whisper fine-tuning experiment. Never updates a vendor or serving model."""

import argparse
import base64
import json
from pathlib import Path

from backend.asr_baseline import evaluate_transcripts
from studio.config import private
from studio.detector import fingerprint, partition
from studio.policy import samples


def update(model, optimizer, features, labels):
    import torch

    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = model(input_features=features, labels=labels).loss
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite training loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return loss.item()


def approved(vault, app):
    rows = []
    with vault.transaction() as db:
        for rid, _, item, review in vault.dataset(db, [app]):
            if not item["permission"]["independent_asr"]:
                continue
            rows.append(
                {
                    "evidence_id": rid,
                    "verbatim_transcript": review["reference"],
                    "split": partition(item["permission"]["speaker"]),
                    "language": item["language"],
                    "wave": samples(base64.b64decode(item["audio"])),
                }
            )
    if {r["split"] for r in rows} != {"train", "validation", "test"}:
        raise ValueError(
            "Need independent, ASR-authorized speakers in all three partitions"
        )
    return rows


def run(vault, app, checkpoint, output):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    if output.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Keep model artifacts outside the checkout")
    if not checkpoint.is_dir() or output.exists():
        raise ValueError("Use a local model and fresh private output path")
    rows = approved(vault, app)
    digest = fingerprint([r["evidence_id"] for r in rows])
    torch.manual_seed(42)
    processor = WhisperProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True
    )
    model.freeze_encoder()
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=1e-5
    )

    def features(row):
        return processor.feature_extractor(
            row["wave"],
            sampling_rate=16000,
            return_tensors="pt",
            return_attention_mask=True,
        )

    @torch.no_grad()
    def score(group):
        model.eval()
        subset = [r for r in rows if r["split"] == group]
        predictions = {}
        for row in subset:
            ids = model.generate(
                **features(row),
                language=row["language"],
                task="transcribe",
                max_new_tokens=220,
            )
            predictions[row["evidence_id"]] = processor.batch_decode(
                ids, skip_special_tokens=True
            )[0]
        result = evaluate_transcripts(subset, predictions)
        return {k: result[k] for k in ("test_clip_count", "micro_wer", "micro_cer")}

    report = {
        "dataset": digest,
        "deployable": False,
        "baseline": {k: score(k) for k in ("validation", "test")},
    }
    losses = []
    for row in rows:
        if row["split"] != "train":
            continue
        processor.tokenizer.set_prefix_tokens(
            language=row["language"], task="transcribe"
        )
        labels = processor.tokenizer(
            row["verbatim_transcript"], return_tensors="pt"
        ).input_ids[:, 1:]
        if labels.size(1) > model.config.max_target_positions:
            raise ValueError("Reference exceeds decoder context")
        losses.append(update(model, optimizer, features(row).input_features, labels))
    report.update(
        steps=len(losses),
        mean_loss=sum(losses) / len(losses),
        candidate={k: score(k) for k in ("validation", "test")},
    )
    if digest != fingerprint([r["evidence_id"] for r in approved(vault, app)]):
        raise ValueError("Eligibility changed during run. Discarding model")
    output.mkdir(mode=0o700)
    model.save_pretrained(output, safe_serialization=True)
    processor.save_pretrained(output)
    (output / "evaluation.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("app")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--rights-confirmed", action="store_true")
    args = p.parse_args()
    _, vault = private()
    if not vault or not args.rights_confirmed:
        p.error("Private vault and confirmed model/data rights required")
    print(json.dumps(run(vault, args.app, args.checkpoint, args.output), indent=2))
