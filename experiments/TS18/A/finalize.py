#!/usr/bin/env python3
"""Build local outputA.zip: validation package (or full cloud results if present)."""
from __future__ import annotations
import hashlib, json, sys, time
from pathlib import Path
from pack import build_zip, sha
ROOT = Path(__file__).resolve().parent


def read(f):
    return json.loads(Path(f).read_text(encoding="utf-8-sig"))


def write(f, v):
    p = Path(f)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(v, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")


def main():
    import os
    os.chdir(ROOT)
    plan = read("plan.json")
    workflow = read("workflow.json")
    sv = read("source/local_validation.json")
    lv = read("local_validation.json")
    if not (sv.get("all_passed") and lv.get("all_passed")):
        raise AssertionError("local validation reports not all passed")
    for f, h in {**plan["code"], **plan["inputs"]}.items():
        if not Path(f).is_file() or sha(f) != h:
            raise AssertionError("plan hash mismatch: " + f)
    units = plan["units"]
    results_present = sum(1 for u in units if (Path("result") / u / "done.json").is_file())
    weights_present = (Path("weights") / plan["selected_source"]).is_dir()
    full = results_present == len(units) and weights_present
    status = {
        "schema": "ts18-a-output-status-v1",
        "mode": "full_cloud_results" if full else "local_validation_only",
        "selected_source": plan["selected_source"],
        "targets": plan["targets"],
        "units_total": len(units),
        "result_done_present": results_present,
        "weights_present": bool(weights_present),
        "note": "No cloud run was performed for this local deliverable; result/weights are produced only by cloud job.py on a CUDA GPU." if not full else "Full result package.",
        "utc": time.time(),
    }
    Path("local_audit").mkdir(exist_ok=True)
    write("local_audit/OUTPUT_STATUS.json", status)
    hashes = {
        "schema": "ts18-a-config-hashes-local-v1",
        "plan_sha256": sha("plan.json"),
        "workflow_sha256": sha("workflow.json"),
        "source_config_sha256": sha("source/config.json"),
        "selection_sha256": sha("selection.json"),
        "inputA_zip_sha256": sha("inputA.zip"),
        "source_local_validation_sha256": sha("source/local_validation.json"),
        "local_validation_sha256": sha("local_validation.json"),
        "selected_source": plan["selected_source"],
        "selection_rule": plan["source_training"]["selection_rule"],
        "groups": plan["groups"],
    }
    write("config_hashes_local.json", hashes)
    files = {}
    for f in ["plan.json", "workflow.json", "selection.json", "source/config.json",
              "source/local_validation.json", "local_validation.json", "inputA_manifest.json",
              "config_hashes_local.json", "bundle/protocol_template.json", "bundle/protocol.json",
              "source/screening/" + plan["selected_source"] + ".json"]:
        if Path(f).is_file():
            files[f] = sha(f)
    for f in plan["code"]:
        if Path(f).is_file():
            files[f] = sha(f)
    for p in sorted(Path("local_audit").rglob("*")):
        if p.is_file():
            files[p.as_posix()] = sha(p)
    for p in sorted(Path("source/screening").glob("*.json")):
        files[p.as_posix()] = sha(p)
    if full:
        for p in sorted(Path("weights").rglob("*")):
            if p.is_file():
                files[p.as_posix()] = sha(p)
        for u in units:
            d = Path("result") / u
            for p in sorted(d.iterdir()):
                if p.is_file():
                    files[p.as_posix()] = sha(p)
        for f in ["verify_report.json", "seal.json", "models.json", "config_hashes.json"]:
            if Path(f).is_file():
                files[f] = sha(f)
        for p in sorted(Path("analysis").glob("*.csv")) if Path("analysis").exists() else []:
            files[p.as_posix()] = sha(p)
    manifest = {"schema": "ts18-a-output-manifest-v1", "members": [{"path": k, "sha256": v, "bytes": Path(k).stat().st_size} for k, v in sorted(files.items())],
                "status": status, "plan_sha256": sha("plan.json"), "workflow_sha256": sha("workflow.json")}
    write("outputA_manifest.json", manifest)
    files["outputA_manifest.json"] = sha("outputA_manifest.json")
    members = list(files)
    h = build_zip(ROOT, Path("outputA.zip"), members)
    print("OUTPUT", "mode=" + status["mode"], "bytes", Path("outputA.zip").stat().st_size, "members", len(members), "sha256", h, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
