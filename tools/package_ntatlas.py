"""Build the prepared neurotransmitter atlas and package it for OSF.

Builds both sources (PET, mRNA) from the raw maps, adds the functional
products from the full GSP1000 connectome, and writes one zip per source
holding only the functional network maps and the functional diversity map
(plus a fingerprint of the input maps; the input maps themselves are not
redistributed -- ``lacuna fetch ntatlas`` rebuilds them from their sources).
A manifest records the SHA-256 and size of each zip:

    python tools/package_ntatlas.py \\
        --func-connectome-path ~/.cache/lacuna/connectomes/gsp1000 \\
        --work-dir build/ntatlas_work --out-dir build/ntatlas_upload

Expect about 23 minutes and 11 GB of RAM per source for the functional
products. Every step is skipped when its output already exists, so an
interrupted run can simply be restarted.

Upload ``ntatlas-pet.zip`` and ``ntatlas-mrna.zip`` to the lacuna-data OSF
project (https://osf.io/yz9mb/), then copy each file's OSF id, together with
the manifest's sha256 and size, into ``NTATLAS_ARCHIVES`` in
``src/lacuna/reference/ntatlas_archive.py``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

from lacuna import __version__
from lacuna.cli.main import main as lacuna_main
from lacuna.prepare.profiling import build_bundled_ntatlas
from lacuna.reference.ntatlas_archive import (
    BUNDLED_NT_SOURCES,
    archive_members,
    sha256_of,
    write_archive,
)
from lacuna.reference.store import load_set

MANIFEST_FILENAME = "ntatlas_manifest.json"


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).parent,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--func-connectome-path", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    build_bundled_ntatlas(args.work_dir, verbose=True)
    code = lacuna_main(
        [
            "prepare",
            "ntp",
            "--ntatlas-dir",
            str(args.work_dir),
            "--func-connectome-path",
            str(args.func_connectome_path),
        ]
    )
    if code != 0:
        print("prepare ntp failed; nothing packaged.", file=sys.stderr)
        return code

    manifest = {
        "lacuna_version": __version__,
        "git_commit": _git_commit(),
        "built": date.today().isoformat(),
        "functional_connectome": args.func_connectome_path.name,
        "archives": {},
    }
    for source in BUNDLED_NT_SOURCES:
        set_dir = args.work_dir / source
        refset = load_set(set_dir)
        archive = write_archive(set_dir, args.out_dir / f"ntatlas-{source}.zip")
        manifest["archives"][source] = {
            "filename": archive.name,
            "sha256": sha256_of(archive),
            "size_bytes": archive.stat().st_size,
            "n_files": len(archive_members(set_dir)) + 1,  # + the input fingerprint
            "targets": list(refset.targets),
            "normalize": refset.metadata.get("normalize"),
        }
        size_mb = archive.stat().st_size / 1e6
        print(f"{archive} ({size_mb:.0f} MB)")

    manifest_path = args.out_dir / MANIFEST_FILENAME
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"manifest -> {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
