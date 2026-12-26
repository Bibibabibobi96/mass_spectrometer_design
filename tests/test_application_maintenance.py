"""Exercise the desktop actions only on fresh local evidence, without any solver."""

from pathlib import Path
import sys

import pytest

from msdesign.application import maintenance as data
from msdesign.execution import ownership
from msdesign.store.index import operation_status
from msdesign.store.results import record_result


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.setattr(ownership, "_directory", lambda: tmp_path/"coordination")
    root = data.ensure_root(tmp_path/"workspace").path
    job = root/"jobs"/"bench"
    native = job/"native"
    native.mkdir(parents=True)
    (native/"field").write_bytes(b"response")
    field, = record_result(native, "solver", [("field", None, ["field"])], basis="fixture/1", sources=())
    (job/"input.json").write_bytes(b"{}")
    (job/"result.h5").write_bytes(b"untouched")
    record_result(job, "report", [("desktop", None, ["input.json", "result.h5"])],
                  basis="report/1", sources=(field,))
    return root, job


def _confirm(plan):
    return data.execute(plan, {plan.key: data.approval(plan)}.get)


def test_explicit_preview_archive_verify_restore_on_another_root(study, tmp_path):
    root, job = study
    assert data.ensure_root(root).path == root
    with pytest.raises(ValueError, match="other data roots"):
        data.ensure_root(job)
    assert [path for _, path in data.owners(root)] == [job, job/"native"]
    records, report = data.job_inventory(job)
    assert report.occupied.verified_bytes == 11 and data.capacity(root)[0]["peak"] == 0
    plan = data.plan_for("archive", job, records=records, destination=root)
    assert plan.volumes and not plan.blockers and not (root/"archives").exists()
    with pytest.raises(PermissionError):
        data.execute(plan, lambda key: None)
    assert operation_status(job, plan.id) is None
    receipt = _confirm(plan)
    archive = Path(receipt["result"]["folder"])
    assert _confirm(plan)["result"]["folder"] == str(archive)
    other = tmp_path/"other"
    owner = data.recovery_owner(other)
    check = _confirm(data.plan_for("verify", owner, archive=archive))
    assert check["result"]["content"] == "verified"
    recovered = _confirm(data.plan_for("restore", owner, archive=archive, destination=other))
    folder = Path(recovered["result"]["folder"])
    assert (folder/"data"/records[0].batch/"result.h5").read_bytes() == b"untouched"
    assert (job/"result.h5").read_bytes() == b"untouched"


@pytest.mark.skipif(sys.platform != "win32", reason="Reversible quarantine requires local NTFS")
def test_quarantine_only_after_verified_copy_then_return(study):
    root, job = study
    owner = job/"native"
    records, _ = data.job_inventory(owner)
    assert data.plan_for("quarantine", owner, records=records, destination=root).blockers
    _confirm(data.plan_for("archive", owner, records=records, destination=root))
    plan = data.plan_for("quarantine", owner, records=records, destination=root)
    assert not plan.blockers and _confirm(plan)["result"]["removed"] == 0
    records, report = data.job_inventory(owner)
    assert report.occupied.quarantined_bytes == 8 and not (owner/"field").exists()
    undo = data.plan_for("reinstate", owner, operation=records[0].files[0].withdrawal)
    assert _confirm(undo)["result"]["confirmed"] == 1
    assert (owner/"field").read_bytes() == b"response"
