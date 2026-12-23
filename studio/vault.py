"""Single-host research vault. No raw recording is written outside encrypted records."""

import base64
import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

from cryptography.fernet import Fernet

from backend.asr_review import normalize_tokens
from studio.detector import Detector, Example, fingerprint, train
from studio.policy import FEATURES, extract, samples


class Vault:
    def __init__(self, path: Path, key: str):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.box = Fernet(key)
        with self.transaction() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS records(
              id TEXT PRIMARY KEY, app TEXT, expires INTEGER, payload BLOB);
            CREATE INDEX IF NOT EXISTS by_app ON records(app,expires);
            CREATE TABLE IF NOT EXISTS versions(
              id TEXT PRIMARY KEY, payload BLOB);
            CREATE TABLE IF NOT EXISTS dependencies(
              version TEXT REFERENCES versions ON DELETE CASCADE,
              record TEXT REFERENCES records ON DELETE CASCADE, PRIMARY KEY(version,record));
            CREATE TABLE IF NOT EXISTS deployments(
              app TEXT PRIMARY KEY, version TEXT REFERENCES versions ON DELETE CASCADE);
            CREATE TABLE IF NOT EXISTS audit(
              stamp INTEGER, app TEXT, actor TEXT, event TEXT, item TEXT);
            """)

    @contextmanager
    def transaction(self):
        db = sqlite3.connect(self.path, timeout=15)
        try:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA secure_delete=ON")
            with db:
                db.execute("BEGIN IMMEDIATE")
                if db.execute(
                    "SELECT 1 FROM sqlite_master WHERE name='records'"
                ).fetchone():
                    for rid, app in db.execute(
                        "SELECT id,app FROM records WHERE expires<=?", (time.time(),)
                    ).fetchall():
                        self._erase(db, app, rid, "expiry")
                yield db
        finally:
            db.close()

    def seal(self, context, data):
        return self.box.encrypt(
            json.dumps([context, data], ensure_ascii=False).encode()
        )

    def open(self, context, blob):
        key, data = json.loads(self.box.decrypt(blob))
        if context != key:
            raise ValueError("Record scope mismatch")
        return data

    @staticmethod
    def log(db, app, actor, event, item):
        db.execute(
            "INSERT INTO audit VALUES(?,?,?,?,?)",
            (int(time.time()), app, actor, event, item),
        )

    def _erase(self, db, app, rid, actor):
        db.execute(
            "DELETE FROM versions WHERE id IN (SELECT version FROM dependencies WHERE record=?)",
            (rid,),
        )
        db.execute("DELETE FROM records WHERE id=? AND app=?", (rid, app))
        self.log(db, app, actor, "erased", rid)

    def get(self, db, app, rid):
        row = db.execute(
            "SELECT expires,payload FROM records WHERE app=? AND id=?", (app, rid)
        ).fetchone()
        if not row:
            raise LookupError("Record unavailable")
        return self.open([app, rid, row[0]], row[1]), row[0]

    def save(self, db, app, rid, item, expires):
        db.execute(
            "UPDATE records SET payload=? WHERE id=? AND app=?",
            (self.seal([app, rid, expires], item), rid, app),
        )

    def collect(
        self,
        app,
        actor,
        audio,
        transcript,
        language,
        source,
        history,
        permissions,
        confidence=None,
        other="",
    ):
        if not permissions.retain or source not in {"prisma", "whisper", "integration"}:
            raise ValueError("Real permissioned original audio required")
        if permissions.collaborate and app not in permissions.participants:
            raise ValueError("Include the originating app")
        pcm = samples(audio)
        if len(pcm) < 4000:
            raise ValueError("At least 250 ms of audio required")
        if abs(pcm).max() < 0.001:
            raise ValueError("Silent audio")
        digest = sha256(pcm.tobytes()).hexdigest()
        item = {
            "audio": base64.b64encode(audio).decode(),
            "pcm": digest,
            "hypothesis": transcript,
            "language": language,
            "source": source,
            "history": history,
            "reviews": {},
            "owner": actor,
            "confidence": confidence,
            "other": other,
            "permission": permissions.model_dump(),
            "approved": False,
        }
        rid = uuid.uuid4().hex
        expires = int(time.time()) + permissions.days * 86400
        with self.transaction() as db:
            db.execute(
                "INSERT INTO records VALUES(?,?,?,?)",
                (rid, app, expires, self.seal([app, rid, expires], item)),
            )
            self.log(db, app, actor, "retained", rid)
        return rid

    def erase(self, app, actor, rid):
        with self.transaction() as db:
            self.get(db, app, rid)
            self._erase(db, app, rid, actor)

    @staticmethod
    def status(item):
        reviews = list(item["reviews"].values())
        if len(reviews) < 2:
            return "pending"
        a, b = reviews
        if (
            a["category"] == "uncertain"
            or a["category"] != b["category"]
            or normalize_tokens(a["reference"]) != normalize_tokens(b["reference"])
        ):
            return "disputed"
        return "approved" if item["approved"] else "agreed"

    def queue(self, app, actor, role):
        with self.transaction() as db:
            results = []
            for rid, expires, blob in db.execute(
                "SELECT id,expires,payload FROM records WHERE app=?", (app,)
            ):
                item = self.open([app, rid, expires], blob)
                state = self.status(item)
                if role == "review" and (
                    state != "pending"
                    or actor in item["reviews"]
                    or actor == item["owner"]
                ):
                    continue
                results.append(
                    {
                        "id": rid,
                        "status": state,
                        "language": item["language"],
                        "expires": expires,
                        "can_review": role == "review",
                        "reviews": len(item["reviews"]),
                        "training_opt_in": item["permission"]["training"],
                    }
                )
            return results

    def listen(self, app, actor, rid):
        with self.transaction() as db:
            item, _ = self.get(db, app, rid)
            if (
                actor in item["reviews"]
                or actor == item["owner"]
                or self.status(item) != "pending"
            ):
                raise ValueError("No open independent review")
            self.log(db, app, actor, "retrieved", rid)
            return base64.b64decode(item["audio"])

    def lock_reference(self, app, actor, rid, review):
        with self.transaction() as db:
            item, expires = self.get(db, app, rid)
            if (
                actor == item["owner"]
                or actor in item["reviews"]
                or self.status(item) != "pending"
            ):
                raise ValueError("Independent review required")
            if not db.execute(
                "SELECT 1 FROM audit WHERE actor=? AND item=? AND app=? AND event='retrieved'",
                (actor, rid, app),
            ).fetchone():
                raise ValueError("Retrieve original first")
            if not review.listened or not normalize_tokens(review.reference):
                raise ValueError("Listening and verbatim reference required")
            locked = item.setdefault("locked", {})
            if actor in locked and locked[actor] != review.reference:
                raise ValueError("Reference already locked")
            locked[actor] = review.reference
            self.save(db, app, rid, item, expires)
            self.log(db, app, actor, "locked", rid)
            return item["hypothesis"]

    def review(self, app, actor, rid, review):
        with self.transaction() as db:
            item, expires = self.get(db, app, rid)
            if (
                actor in item["reviews"]
                or actor == item["owner"]
                or self.status(item) != "pending"
            ):
                raise ValueError("Independent review required")
            ref = item.get("locked", {}).get(actor)
            if not ref:
                raise ValueError("Lock a blind transcript first")
            if review.category not in {"clean", "uncertain"} and normalize_tokens(
                ref
            ) == normalize_tokens(item["hypothesis"]):
                raise ValueError("Matching words cannot be labeled as an ASR error")
            item["reviews"][actor] = {"category": review.category, "reference": ref}
            self.save(db, app, rid, item, expires)
            self.log(db, app, actor, "reviewed", rid)
            return self.status(item)

    def approve(self, app, actor, rid, grant):
        with self.transaction() as db:
            item, expires = self.get(db, app, rid)
            if self.status(item) != "agreed" or not item["permission"]["training"]:
                raise ValueError(
                    "Matching reviews and specific training consent required"
                )
            if not (grant.rights and grant.screened and grant.speaker_verified):
                raise ValueError(
                    "Confirm provider rights, privacy and speaker grouping"
                )
            if grant.collaborate and not item["permission"]["collaborate"]:
                raise ValueError("Missing cross-app permission")
            item["approved"] = grant.model_dump()
            self.save(db, app, rid, item, expires)
            self.log(db, app, actor, "approved", rid)

    def dataset(self, db, apps):
        seen = set()
        for app in sorted(apps):
            for rid, expires, blob in db.execute(
                "SELECT id,expires,payload FROM records WHERE app=? ORDER BY id", (app,)
            ):
                item = self.open([app, rid, expires], blob)
                if self.status(item) != "approved":
                    continue
                if len(apps) > 1 and not (
                    item["approved"]["collaborate"]
                    and item["permission"]["collaborate"]
                    and set(apps) <= set(item["permission"]["participants"])
                ):
                    continue
                if item["pcm"] in seen:
                    raise ValueError("Duplicate PCM in dataset")
                seen.add(item["pcm"])
                first = next(iter(item["reviews"].values()))
                yield rid, app, item, first

    def fit(self, apps, actor):
        with self.transaction() as db:
            ids = []
            examples = []
            for rid, app, item, first in self.dataset(db, apps):
                ids.append(rid)
                features = extract(
                    item["hypothesis"],
                    item["other"],
                    base64.b64decode(item["audio"]),
                    item["confidence"],
                )
                examples.append(
                    Example(
                        item["permission"]["speaker"],
                        item["language"],
                        first["category"],
                        features,
                        app,
                        item["permission"]["variety"],
                    )
                )
            if {r.app for r in examples} != set(apps):
                raise ValueError("Missing eligible data for a participating app")
            report = train(examples)
            vid = uuid.uuid4().hex
            report.update(
                id=vid,
                apps=sorted(apps),
                dataset=fingerprint(ids),
                created=int(time.time()),
            )
            db.execute(
                "INSERT INTO versions VALUES(?,?)", (vid, self.seal(vid, report))
            )
            db.executemany(
                "INSERT INTO dependencies VALUES(?,?)", [(vid, rid) for rid in ids]
            )
            for app in apps:
                self.log(db, app, actor, "trained", vid)
            return report

    def versions(self, app):
        with self.transaction() as db:
            out = []
            for vid, blob in db.execute("SELECT * FROM versions ORDER BY rowid DESC"):
                v = self.open(vid, blob)
                if app in v["apps"]:
                    # Application operators receive only their own metrics.
                    out.append(
                        {
                            "id": vid,
                            "created": v["created"],
                            "eligible": not v["blocked_by"],
                            "metrics": v["slices"].get("app/" + app),
                        }
                    )
            return out

    def activate(self, app, actor, vid):
        with self.transaction() as db:
            if vid == "rules":
                db.execute("DELETE FROM deployments WHERE app=?", (app,))
            else:
                row = db.execute(
                    "SELECT payload FROM versions WHERE id=?", (vid,)
                ).fetchone()
                if not row:
                    raise LookupError("Unknown version")
                v = self.open(vid, row[0])
                if (
                    app not in v["apps"]
                    or v["blocked_by"]
                    or v["features"] != list(FEATURES)
                ):
                    raise ValueError("Promotion gate failed")
                db.execute("INSERT OR REPLACE INTO deployments VALUES(?,?)", (app, vid))
            self.log(db, app, actor, "activated", vid)

    def current(self, app):
        with self.transaction() as db:
            row = db.execute(
                "SELECT id,payload FROM versions JOIN deployments ON id=version WHERE app=?",
                (app,),
            ).fetchone()
            if row:
                v = self.open(*row)
                if (
                    app in v["apps"]
                    and not v["blocked_by"]
                    and v["features"] == list(FEATURES)
                ):
                    return row[0], Detector(**v["model"])
            return "rules", None
