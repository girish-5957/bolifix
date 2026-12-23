"""Private offline jobs. No external upload, secrets, model promotion or automatic schedules."""

import argparse
import json
import sqlite3
from pathlib import Path

from backend.dataset_validation import validate_candidates
from backend.quality_gate import candidate_manifest
from studio.config import private
from studio.detector import Example, train
from studio.policy import extract


def legacy(assignments, db, audio_dir, root):
    rows = candidate_manifest(db_path=db, audio_dir=audio_dir, project_root=root)
    report = validate_candidates(
        candidates=rows, speaker_assignments=assignments, project_root=root
    )
    if not report["ready_for_local_split"]:
        raise ValueError([i["code"] for i in report["issues"]])
    with sqlite3.connect(db) as con:
        labels = dict(con.execute("SELECT evidence_id,error_category FROM asr_reviews"))
    speakers = {r["evidence_id"]: r["speaker_code"] for r in assignments}
    items = []
    for row in rows:
        eid = row["evidence_id"]
        label = labels[eid]
        if label == "uncertain":
            raise ValueError("Uncertain review")
        label = "clean" if label == "no_observed_error" else label
        items.append(
            Example(
                speakers[eid],
                row["language_hint"],
                label,
                extract(
                    row["model_hypothesis"],
                    audio=(root / row["audio_path"]).read_bytes(),
                ),
            )
        )
    report = train(items)
    report["blocked_by"].append("legacy offline evaluation only")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", choices=["legacy", "collaborate", "partner-count", "expire"])
    p.add_argument("apps", nargs="*")
    p.add_argument("--assignments", type=Path)
    p.add_argument("--rights-confirmed", action="store_true")
    opts = p.parse_args()
    if opts.job == "legacy":
        if not opts.assignments or not opts.rights_confirmed:
            p.error(
                "Provide --assignments and verify provider terms before --rights-confirmed"
            )
        root = Path(__file__).resolve().parents[1]
        report = legacy(
            json.loads(opts.assignments.read_text()),
            root / "storage/bolifix.sqlite3",
            root / "storage/recordings",
            root,
        )
    else:
        users, vault = private()
        if not vault:
            p.error("Set BOLIFIX_PRIVATE_DIR")
        apps = set(opts.apps)
        if not apps <= {u.app for u in users.values()}:
            p.error("Unknown participant")
        if opts.job == "collaborate":
            if len(apps) < 2 or not opts.rights_confirmed:
                p.error(
                    "Verify inter-app authorizations for at least two apps and specify --rights-confirmed"
                )
            report = vault.fit(apps, "local-operator")
        elif opts.job == "partner-count":
            if len(apps) != 1:
                p.error("Choose one app")
            with vault.transaction() as db:
                count = sum(
                    item["permission"]["partner_research"]
                    for _, _, item, _ in vault.dataset(db, apps)
                )
            report = {
                "possible_research_candidates": count,
                "export_authorized": False,
                "requires": [
                    "Gnani agreement",
                    "specific transfer consent",
                    "provider licensing",
                    "independent evaluation",
                ],
            }
        else:
            with vault.transaction():
                pass
            report = {"expiry_check": "done"}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
