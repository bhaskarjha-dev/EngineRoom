"""Run Go controller envtest suite and record verified pass counts into results/platform."""

from __future__ import annotations

import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from engineroom.eval.scorer import current_git_sha


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    controller_dir = repo_root / "controller"
    out_file = repo_root / "results" / "platform" / "envtest_summary.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    local_paths = [
        str(Path.home() / ".local" / "bin"),
        str(Path.home() / ".local" / "go" / "bin"),
        str(Path.home() / "go" / "bin"),
    ]
    env["PATH"] = os.pathsep.join([*local_paths, env.get("PATH", "")])
    if not env.get("KUBEBUILDER_ASSETS"):
        bin_dir = Path.home() / ".local" / "share" / "kubebuilder-envtest"
        direct_assets = (
            sorted((bin_dir / "k8s").glob("1.37*")) if (bin_dir / "k8s").exists() else []
        )
        if direct_assets:
            env["KUBEBUILDER_ASSETS"] = str(direct_assets[-1])
        else:
            res = subprocess.run(
                ["setup-envtest", "use", "1.37.0", "--bin-dir", str(bin_dir), "-p", "path"],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            env["KUBEBUILDER_ASSETS"] = res.stdout.strip()

    proc = subprocess.run(
        ["go", "test", "-json", "./..."],
        cwd=controller_dir,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    passed_subtests: list[str] = []
    failed_tests: list[str] = []
    for ln in proc.stdout.splitlines():
        if not ln.strip():
            continue
        ev = json.loads(ln)
        action = ev.get("Action")
        test_name = ev.get("Test", "")
        if not test_name:
            continue
        # Count leaf scenarios under TestAdapterRolloutEnvTestScenarios plus top-level unit tests
        is_leaf = "/" in test_name or not test_name.startswith("TestAdapterRolloutEnvTestScenarios")
        if action == "pass" and is_leaf:
            passed_subtests.append(test_name)
        elif action == "fail":
            failed_tests.append(test_name)

    if failed_tests:
        raise RuntimeError(f"Go test failures detected: {failed_tests}")

    summary = {
        "schema_version": "1.0.0",
        "timestamp": datetime.now(UTC).isoformat(),
        "commit_sha": current_git_sha(repo_root),
        "passed": len(passed_subtests),
        "total": len(passed_subtests) + len(failed_tests),
        "tests": passed_subtests,
        "kubebuilder_assets": Path(env["KUBEBUILDER_ASSETS"]).name,
    }
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Recorded {summary['passed']}/{summary['total']} passing Go tests to {out_file}")


if __name__ == "__main__":
    main()
