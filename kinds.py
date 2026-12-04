#!/usr/bin/env python3
"""The minerals: what kind of file a line of QtPass lives in.

One git-of-theseus run per kind (monthly cohorts, weekly samples), so the
wall knows for every month how much of its source, tests, docs, build
files and forms still survives at every moment.

    python3 kinds.py REPO [BRANCH]   -> data/kinds/<kind>/cohorts.json

Translations (localization/*.ts) are not rock: they are the river.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# (kind, what the card calls it, --only patterns, --ignore patterns).
# Bottom to top inside every month's layer: the code and what ships with
# it, then the tests that hold it.
KINDS = [
    ("source", "source", ["*.cpp", "*.h"], ["tests/*"]),
    ("forms", "forms", ["*.ui", "*.qrc"], []),
    ("build", "build & CI",
     ["*.pro", "*.pri", "*.yml", "*.yaml", "*.sh", "*.py", "*.spec", "*.iss",
      "*.cmd", "*.bat", "*.mak", "*.toml", "*.json", "*.desktop", "*.plist",
      "*.rc", "*.xml", "*.pbxproj", "*Dockerfile",
      # a leading dot is not matched by "*": name the dot directories
      ".github/*.yml", ".github/*.yaml", ".github/*.toml", ".oss-scanner/*",
      ".signpath/*"],
     ["tests/*", ".opencode/*"]),
    ("docs", "docs", ["*.md", "*.1", "*.dox", ".github/*.md"],
     [".opencode/*", "LICENSES/*"]),
    ("tests", "tests", ["tests/*.cpp", "tests/*.h", "tests/*.pro",
                        "tests/*.sh", "tests/*.py"], []),
]
NAMES = [k[0] for k in KINDS]


def main():
    repo = sys.argv[1]
    branch = sys.argv[2] if len(sys.argv) > 2 else "main"
    tool = os.path.join(HERE, ".venv", "bin", "git-of-theseus-analyze")
    jobs = []
    for kind, _, only, ignore in KINDS:
        out = os.path.join(HERE, "data", "kinds", kind)
        os.makedirs(out, exist_ok=True)
        cmd = [tool, "--branch", branch, "--interval", "604800",
               "--cohortfm", "%Y-%m", "--all-filetypes", "--quiet",
               "--outdir", out]
        for p in only:
            cmd += ["--only", p]
        for p in ignore:
            cmd += ["--ignore", p]
        jobs.append((kind, subprocess.Popen(cmd + [repo])))
    for kind, job in jobs:
        if job.wait():
            sys.exit(f"{kind}: git-of-theseus failed")
        print("done", kind)


if __name__ == "__main__":
    main()
