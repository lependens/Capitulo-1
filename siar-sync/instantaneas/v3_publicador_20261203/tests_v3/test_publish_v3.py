import csv
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from siar_sync_v3 import publish_v3
from siar_sync_v3.runtime import CANONICAL_COLUMNS, RuntimeLedger


class PublishTests(unittest.TestCase):
    def test_publishes_only_csv_and_marks_confirmed_commit(self):
        with tempfile.TemporaryDirectory(prefix="siar-v3-publish-") as tmp:
            root = Path(tmp)
            (root / "csv").mkdir()
            (root / "ledger").mkdir()
            repo = root / "repo"
            repo.mkdir()
            def git(*args):
                return subprocess.run(["git", *args], cwd=repo, capture_output=True, check=True)
            git("init", "-b", "main")
            git("config", "user.email", "test@example.invalid")
            git("config", "user.name", "Test")
            (repo / "README").write_text("fixture")
            git("add", "README")
            git("commit", "-m", "initial")
            row = {key: "" for key in CANONICAL_COLUMNS}
            row.update(Fecha="2025-01-01", Estacion="IBXX")
            with (root / "csv/IBXX_datos_completos.csv").open("w", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=CANONICAL_COLUMNS)
                writer.writeheader(); writer.writerow(row)
            with RuntimeLedger(root / "ledger/state.sqlite") as ledger:
                ledger.connection.execute(
                    "INSERT INTO v3_publication VALUES (?,?,?,?,?)",
                    ("IBXX", "2025-01-01", "fixture", "PENDING", None),
                )
                ledger.connection.commit()
            def fake_push(token, relative_paths):
                git("add", "--", *relative_paths)
                git("commit", "-m", "publish")
                return True, "ok"
            with patch.object(publish_v3, "ROOT", root), patch.object(publish_v3, "REPO", repo), \
                 patch.object(publish_v3.siar_worker, "push_to_github", side_effect=fake_push):
                self.assertEqual(publish_v3.publish_pending("fixture"), "publicaci�n completada")
            with RuntimeLedger(root / "ledger/state.sqlite") as ledger:
                row = ledger.connection.execute("SELECT state,git_commit FROM v3_publication").fetchone()
                self.assertEqual(row["state"], "PUBLISHED")
                self.assertEqual(len(row["git_commit"]), 40)
