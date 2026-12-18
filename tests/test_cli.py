"""Tests for TrustEval CLI commands (check, run, gate)."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from trusteval.cli import app

runner = CliRunner()


def test_cli_version_and_check() -> None:
    res_ver = runner.invoke(app, ["--version"])
    assert res_ver.exit_code == 0
    assert "trusteval" in res_ver.stdout

    res_check = runner.invoke(app, ["check"])
    assert res_check.exit_code == 0
    assert "is ready" in res_check.stdout


def test_cli_run_dry_run(tmp_path: Path) -> None:
    ds_file = tmp_path / "test.jsonl"
    ds_file.write_text(
        json.dumps({"id": "c1", "input": "Hello", "reference": "World"}) + "\n",
        encoding="utf-8",
    )
    result = runner.invoke(app, ["run", "-d", str(ds_file), "--dry-run"])
    assert result.exit_code == 0
    assert "Dry run (1 cases" in result.stdout


def test_cli_run_and_gate_e2e(tmp_path: Path) -> None:
    ds_file = tmp_path / "test.jsonl"
    ds_file.write_text(
        json.dumps({"id": "c1", "input": "What is 2+2?", "reference": "4"})
        + "\n"
        + json.dumps({"id": "c2", "input": "Capital of France?", "reference": "Paris"})
        + "\n",
        encoding="utf-8",
    )
    db_file = tmp_path / "cli_test.db"
    cache_file = tmp_path / "cli_cache.db"

    # Run 1
    res1 = runner.invoke(
        app,
        [
            "run",
            "-d",
            str(ds_file),
            "-m",
            "mock",
            "-e",
            "exact_match",
            "--db",
            str(db_file),
            "--cache-db",
            str(cache_file),
        ],
    )
    assert res1.exit_code == 0
    run1_id = res1.stdout.split("Run ")[1].split(" ")[0]

    # Run 2
    res2 = runner.invoke(
        app,
        [
            "run",
            "-d",
            str(ds_file),
            "-m",
            "mock",
            "-e",
            "exact_match",
            "--db",
            str(db_file),
            "--cache-db",
            str(cache_file),
        ],
    )
    assert res2.exit_code == 0
    run2_id = res2.stdout.split("Run ")[1].split(" ")[0]

    # Gate
    md_out = tmp_path / "gate.md"
    res_gate = runner.invoke(
        app,
        [
            "gate",
            "-b",
            run1_id,
            "-c",
            run2_id,
            "-e",
            "exact_match",
            "--db",
            str(db_file),
            "--markdown-out",
            str(md_out),
        ],
    )
    assert res_gate.exit_code == 0
    assert "PASS" in res_gate.stdout
    assert md_out.exists()


def test_cli_export_and_file_based_gate(tmp_path: Path) -> None:
    import asyncio

    from trusteval import (
        CallableAdapter,
        ExactMatchEvaluator,
        RunConfig,
        SQLiteStore,
        load_dataset,
        run_evaluation,
    )

    ds_file = tmp_path / "ds40.jsonl"
    ds_file.write_text(
        "\n".join(
            json.dumps({"id": f"c{i}", "input": f"Q{i}", "reference": f"A{i}"}) for i in range(40)
        )
        + "\n",
        encoding="utf-8",
    )
    loaded = load_dataset(ds_file)
    db_file = tmp_path / "runs.db"
    store = SQLiteStore(db_file)
    try:
        cfg = RunConfig(
            dataset_path=str(ds_file),
            target="mock",
            model="mock",
            evaluators=["exact_match"],
        )

        def _run(output_fn: object) -> str:
            adapter = CallableAdapter(output_fn)  # type: ignore[arg-type]
            rec = asyncio.run(
                run_evaluation(
                    dataset=loaded,
                    target=adapter,
                    evaluators=[ExactMatchEvaluator()],
                    config=cfg,
                    store=store,
                )
            )
            return rec.id

        good = _run(lambda c: c.reference or "")
        aa = _run(lambda c: c.reference or "")
        bad = _run(lambda c: (c.reference or "") if int(c.id[1:]) < 10 else "wrong")
    finally:
        store.close()

    files: dict[str, Path] = {}
    for name, run_id in (("good", good), ("aa", aa), ("bad", bad)):
        out = tmp_path / f"{name}.json"
        res = runner.invoke(app, ["export", run_id, "--out", str(out), "--db", str(db_file)])
        assert res.exit_code == 0, res.stdout
        assert "40 cases" in res.stdout
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert payload["format"] == "trusteval.run.v1"
        assert len(payload["cases"]) == 40
        files[name] = out

    missing_out = runner.invoke(
        app, ["export", "missing-run", "--out", str(tmp_path / "x.json"), "--db", str(db_file)]
    )
    assert missing_out.exit_code == 2

    aa_gate = runner.invoke(
        app,
        [
            "gate",
            "--baseline-file",
            str(files["good"]),
            "--candidate-file",
            str(files["aa"]),
            "-e",
            "exact_match",
        ],
    )
    assert aa_gate.exit_code == 0, aa_gate.stdout
    assert "PASS" in aa_gate.stdout

    bad_md = tmp_path / "bad_gate.md"
    bad_gate = runner.invoke(
        app,
        [
            "gate",
            "--baseline-file",
            str(files["good"]),
            "--candidate-file",
            str(files["bad"]),
            "-e",
            "exact_match",
            "--markdown-out",
            str(bad_md),
        ],
    )
    assert bad_gate.exit_code == 1
    assert "FAIL" in bad_gate.stdout
    assert bad_md.exists() and "FAIL" in bad_md.read_text(encoding="utf-8")

    single_file = runner.invoke(
        app, ["gate", "--baseline-file", str(files["good"]), "-e", "exact_match"]
    )
    assert single_file.exit_code == 2
    mixed = runner.invoke(
        app,
        [
            "gate",
            "--baseline-file",
            str(files["good"]),
            "--candidate-file",
            str(files["aa"]),
            "-b",
            good,
            "-c",
            aa,
        ],
    )
    assert mixed.exit_code == 2
    neither = runner.invoke(app, ["gate", "-e", "exact_match"])
    assert neither.exit_code == 2
    bad_json = tmp_path / "broken.json"
    bad_json.write_text("{not json", encoding="utf-8")
    broken = runner.invoke(
        app,
        [
            "gate",
            "--baseline-file",
            str(bad_json),
            "--candidate-file",
            str(files["aa"]),
            "-e",
            "exact_match",
        ],
    )
    assert broken.exit_code == 2


def test_cli_gate_inconclusive_exit_code_and_max_mde(tmp_path: Path) -> None:
    def _write(path: Path, values: list[float]) -> None:
        payload = {
            "format": "trusteval.run.v1",
            "cases": {
                f"c{i}": {"exact_match": {"value": v, "status": "ok"}} for i, v in enumerate(values)
            },
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    base = tmp_path / "base.json"
    cand = tmp_path / "cand.json"
    _write(base, [1.0] * 6)
    _write(cand, [0.5, 0.5, 0.5, 1.0, 1.0, 1.0])

    res = runner.invoke(
        app,
        [
            "gate",
            "--baseline-file",
            str(base),
            "--candidate-file",
            str(cand),
            "-e",
            "exact_match",
            "--max-mde",
            "0.10",
        ],
    )
    assert res.exit_code == 3
    assert "INCONCLUSIVE" in res.stdout
    assert "underpowered" in res.stdout

    relaxed = runner.invoke(
        app,
        [
            "gate",
            "--baseline-file",
            str(base),
            "--candidate-file",
            str(cand),
            "-e",
            "exact_match",
            "--max-mde",
            "2.0",
        ],
    )
    assert relaxed.exit_code == 0
    assert "PASS" in relaxed.stdout
