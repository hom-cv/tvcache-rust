"""Rebuild trace task images from hash-checked upstream sources (CPU only)."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import fnmatch
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import time
import urllib.request

BASE_PINS = {
    "ghcr.io/laude-institute/t-bench/python-3-13:20250620":
        "ghcr.io/laude-institute/t-bench/python-3-13@sha256:236734f0cafcce942ca09316d57236c2273a2b5411e116454a22cf6d718d95f5",
    "ghcr.io/laude-institute/t-bench/ubuntu-24-04:20250624":
        "ghcr.io/laude-institute/t-bench/ubuntu-24-04@sha256:d34916434f1304da8b1fc7aeb547d1bee53770a4c4fe0ff4637eaca293d648d5",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def context_files(files, dockerfile):
    """Hide verifier assets while keeping task inputs explicitly copied from tests/."""
    test_inputs = []
    for line in dockerfile.replace("\\\n", " ").splitlines():
        if not re.match(r"(?i)^\s*(COPY|ADD)\s", line):
            continue
        arguments = line.split(None, 1)[1]
        if "--from=" in arguments:
            continue
        arguments = re.sub(r"^--\S+\s+", "", arguments)
        tokens = json.loads(arguments) if arguments.startswith("[") else shlex.split(arguments)
        test_inputs.extend(token.removeprefix("./").rstrip("/") for token in tokens[:-1]
                           if token.removeprefix("./").startswith("tests/"))
    hidden = {"task.yaml", "run-tests.sh", "solution.sh", "solution.yaml", "docker-compose.yaml"}
    return [relative for relative in files if relative not in hidden and
            (not relative.startswith("tests/") or any(
                relative == source or relative.startswith(source + "/") or fnmatch.fnmatch(relative, source)
                for source in test_inputs))]


def prepare(trace, output, tasks, podman=("podman",), sources_only=False):
    started = time.perf_counter()
    manifest = json.loads((trace / "manifest.json").read_text())
    selected = {r["task_id"]: r for r in manifest["tasks"]["tasks"]}
    unknown = set(tasks) - selected.keys()
    if unknown:
        raise ValueError(f"Unknown tasks: {sorted(unknown)}")
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "environments.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {"tasks": {}}
    if config.get("trace_sha256", sha256(trace / "events.jsonl")) != sha256(trace / "events.jsonl"):
        raise ValueError("Use a separate environment directory for a different trace")
    config.setdefault("sources", {})
    config.update({
        "trace_sha256": sha256(trace / "events.jsonl"),
        "manifest_sha256": sha256(trace / "manifest.json"),
        "source_commit": manifest["tasks"]["commit"],
        "network": manifest["network_mode"], "podman_command": list(podman),
        "initial_root_mtime": "1970-01-01 00:00:00 +0000",
        "setup": "Rebuilt upstream task images; isolated pinned verifier dependencies; tests copied only when verifying.",
        "deviations": [
            "Original colleague images are unavailable. Rebuilt image IDs differ from the recording.",
            "The original verifier overlay is unavailable. Rebuilt from recorded dependency pins and verifier command.",
            "Snapshots use Podman filesystem export/import; running processes and sockets are not checkpointed.",
            "Fresh root directory mtime is fixed to 1970-01-01 for identical starting metadata across rollouts; snapshots preserve subsequent changes.",
        ],
    })
    source_url = ("https://raw.githubusercontent.com/harbor-framework/terminal-bench-1/"
                  f"{manifest['tasks']['commit']}/original-tasks")
    tree_path = output / "source-tree.json"
    if not tree_path.exists():
        with urllib.request.urlopen(
            "https://api.github.com/repos/harbor-framework/terminal-bench-1/git/trees/"
            f"{manifest['tasks']['commit']}?recursive=1", timeout=60,
        ) as response:
            tree_path.write_bytes(response.read())
    tree = json.loads(tree_path.read_text())
    if tree.get("truncated") or tree["sha"] != manifest["tasks"]["commit"]:
        raise ValueError("Incomplete or mismatched upstream file tree")
    modes = {entry["path"]: entry["mode"] for entry in tree["tree"]}
    config["source_tree_sha256"] = sha256(tree_path)

    def save():
        config["last_preparation_seconds"] = time.perf_counter() - started
        temporary = config_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(config, indent=2) + "\n")
        temporary.replace(config_path)

    def command(*args):
        return subprocess.check_output([*podman, "--log-level=error", *args], text=True)

    for task in tasks:
        row = selected[task]
        root = output / "sources" / task
        root.mkdir(parents=True, exist_ok=True)

        def download(item):
            relative, expected = item
            path = root / relative
            if relative.startswith("/") or ".." in Path(relative).parts:
                raise ValueError("Unsafe source path")
            if not path.exists() or sha256(path) != expected:
                with urllib.request.urlopen(f"{source_url}/{task}/{relative}", timeout=60) as response:
                    data = response.read()
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError(f"Source hash mismatch: {task}/{relative}")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            mode = modes[f"original-tasks/{task}/{relative}"]
            if mode not in {"100644", "100755"}:
                raise ValueError(f"Unsupported source file mode: {relative} ({mode})")
            path.chmod(int(mode[-3:], 8))
            return relative, sha256(path)

        with ThreadPoolExecutor(max_workers=6) as pool:
            hashes = dict(pool.map(download, row["files_sha256"].items()))
        config["sources"][task] = {"sha256": hashes,
            "modes": {relative: modes[f"original-tasks/{task}/{relative}"] for relative in hashes}}
        if sources_only:
            print(f"Checked source files: {task}", flush=True)
            save()
            continue
        # Resolve all tagged base images before building. Their immutable IDs
        # are saved; every policy then runs the exact same resulting image.
        bases = {}
        dockerfile = (root / "Dockerfile").read_text()
        recorded_bases = config["tasks"].get(task, {}).get("base_images", {})
        stage_users = {}
        final_user = ""
        current_stage = None
        for line in dockerfile.splitlines():
            tokens = line.split()
            if tokens and tokens[0].upper() == "USER":
                final_user = " ".join(tokens[1:])
                if current_stage:
                    stage_users[current_stage] = final_user
            if not tokens or tokens[0].upper() != "FROM":
                continue
            base = next(token for token in tokens[1:] if not token.startswith("--"))
            current_stage = tokens[-1] if len(tokens) >= 4 and tokens[-2].upper() == "AS" else None
            if base in stage_users:
                final_user = stage_users[base]
                if current_stage:
                    stage_users[current_stage] = final_user
                continue
            if base == "scratch" or "$" in base:
                raise ValueError(f"Unsupported base {base!r} in {task}; explicit setup required")
            pinned = recorded_bases.get(base, BASE_PINS.get(base, base))
            command("pull", pinned)
            info = json.loads(command("image", "inspect", pinned))[0]
            final_user = info["Config"].get("User") or ""
            if current_stage:
                stage_users[current_stage] = final_user
            resolved = (info.get("RepoDigests") or [info["Id"]])[0]
            bases[base] = resolved
            dockerfile = re.sub(r"(?im)^(FROM\s+(?:--\S+\s+)*)" + re.escape(base) + r"(?=\s|$)",
                                lambda match: match[1] + resolved, dockerfile)
        for image in re.findall(r"(?im)^COPY\s+--from=(\S+)", dockerfile):
            if image in stage_users or image.isdigit():
                continue
            command("pull", recorded_bases.get(image, image))
            info = json.loads(command("image", "inspect", recorded_bases.get(image, image)))[0]
            resolved = (info.get("RepoDigests") or [info["Id"]])[0]
            bases[image] = resolved
            dockerfile = dockerfile.replace(f"--from={image} ", f"--from={resolved} ")
        build_directory = output / "build"
        build_directory.mkdir(exist_ok=True)
        buildfile = build_directory / f"{task}.Dockerfile"
        # Keep build logs, generated files, hidden tests and reference solutions
        # out of COPY . instructions in upstream task Dockerfiles.
        context = output / "contexts" / task
        if context.exists():
            shutil.rmtree(context)
        context.mkdir(parents=True)
        for relative in context_files(hashes, dockerfile):
            target = context / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / relative, target)
        dependencies = shlex.join(row["verifier_dependencies"])
        dockerfile += (
            "\nUSER root\n"
            "RUN if ! command -v python3 >/dev/null 2>&1 || ! python3 -m venv /opt/tbench-verify; then "
            "apt-get update && apt-get install -y python3 python3-venv && "
            "python3 -m venv /opt/tbench-verify; fi\n"
            f"RUN /opt/tbench-verify/bin/python -m pip install --no-cache-dir {dependencies}\n"
        )
        if final_user:
            dockerfile += f"USER {final_user}\n"
        buildfile.write_text(dockerfile)
        image = f"localhost/tvcache-replay-{task}:prepared"
        log_path = build_directory / f"{task}.log"
        print(f"Preparing {task}; build log: {log_path}", flush=True)
        with log_path.open("w") as log:
            subprocess.run([*podman, "--log-level=error", "build", "--network=host", "--layers",
                            "-f", str(buildfile.resolve()), "-t", image, str(context.resolve())],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        info = json.loads(command("image", "inspect", image))[0]
        metadata = manifest["image_metadata"][task]
        config["tasks"][task] = {
            "image": info["Id"], "tag": image, "workdir": metadata["workdir"],
            "tests": str((root / "tests").resolve()),
            "verifier": shlex.join(row["verifier_command"]),
            "verifier_timeout_seconds": row["max_test_timeout_sec"],
            "source_sha256": hashes, "buildfile_sha256": sha256(buildfile),
            "source_modes": {relative: modes[f"original-tasks/{task}/{relative}"] for relative in hashes},
            "base_images": bases, "original_image_id": metadata["Id"],
        }
        save()
    save()
    return config_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-dir", type=Path, default=Path("tb1-v3-dataset500"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", help="Default: all tasks recorded in the manifest")
    parser.add_argument("--podman", nargs="+", default=["podman"])
    parser.add_argument("--sources-only", action="store_true", help="Fetch/check inputs without pulling or building images")
    args = parser.parse_args()
    tasks = args.tasks or json.loads((args.trace_dir / "manifest.json").read_text())["tasks"]["selected_tasks"]
    print(prepare(args.trace_dir, args.output_dir, tasks, tuple(args.podman), args.sources_only))
