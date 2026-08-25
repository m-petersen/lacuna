"""Integration tests running real vectorstats/mrclusterstats (requires MRtrix3).

Pins the actual MRtrix output behavior the unit tests can only assume:
results land in results/ (output-prefix handling), significance files
use the 1mpvalue naming, and annotation produces valid p-values.
"""

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from lacuna.cli.main import main

pytestmark = [pytest.mark.integration, pytest.mark.requires_mrtrix]

N_SUBJECTS = 8
AFFINE = np.diag([2.0, 2.0, 2.0, 1.0])


def _make_derivatives(root, rng):
    # subjects 5..8 are "group 1" (matches the design fixture); r2 and
    # voxel [2,2,2] carry a planted overwhelming group effect so the
    # significance conventions can be pinned against real MRtrix output
    for i in range(N_SUBJECTS):
        sub = f"sub-{i + 1:02d}"
        group = 1 if i >= N_SUBJECTS // 2 else 0
        anat = root / sub / "anat"
        anat.mkdir(parents=True)
        data = rng.random((6, 6, 6)).astype("float32")
        data[2, 2, 2] = 5.0 * group + 0.1 * rng.random()
        img = nib.Nifti1Image(data, AFFINE)
        nib.save(img, anat / f"{sub}_space-MNI152NLin6Asym_method-fnm_desc-tmap_statmap.nii.gz")
        values = rng.random(6)
        values[2] = 5.0 * group + 0.1 * rng.random()
        pd.DataFrame({"element": [f"r{j}" for j in range(6)], "value": values}).to_csv(
            anat / f"{sub}_atlas-testatlas_method-fd_parcelstats.tsv", sep="\t", index=False
        )


@pytest.fixture
def stats_inputs(tmp_path):
    rng = np.random.default_rng(42)
    derivs = tmp_path / "derivatives"
    _make_derivatives(derivs, rng)
    design = tmp_path / "design.tsv"
    pd.DataFrame(
        {
            "participant_id": [f"sub-{i + 1:02d}" for i in range(N_SUBJECTS)],
            "intercept": [1] * N_SUBJECTS,
            "group": [0, 0, 0, 0, 1, 1, 1, 1],
        }
    ).to_csv(design, sep="\t", index=False)
    contrasts = tmp_path / "contrasts.txt"
    contrasts.write_text("0 1\n0 -1\n")
    mask = tmp_path / "mask.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((6, 6, 6), dtype="uint8"), AFFINE), mask)
    return derivs, design, contrasts, mask, tmp_path


def test_vectorstats_end_to_end(stats_inputs):
    derivs, design, contrasts, _, tmp_path = stats_inputs
    out = tmp_path / "stats_parcel"
    exit_code = main(
        [
            "statistics",
            str(derivs),
            "fd",
            "testatlas",
            str(out),
            "--design",
            str(design),
            "--contrasts",
            str(contrasts),
            "--nshuffles",
            "100",
        ]
    )
    assert exit_code == 0
    results = list((out / "results").iterdir())
    assert results, "vectorstats produced no output files"
    # pin the 1mpvalue naming convention our annotation relies on
    assert any("1mpvalue" in f.name for f in results)
    annotated = out / "results" / "annotated.tsv"
    assert annotated.is_file()
    df = pd.read_csv(annotated, sep="\t")
    assert list(df["element"])[:2] == ["r0", "r1"]
    pcols = [c for c in df.columns if "pvalue" in c]
    assert pcols
    for c in pcols:
        assert df[c].between(0.0, 1.0).all()
    # pins the MRtrix p-value conventions: BOTH fwe_1mpvalue and
    # uncorrected_pvalue are written as 1-p (verified 3.0.3), and the
    # annotation converts both to true p — so the planted overwhelming
    # effect in r2 (contrast t1 = +group) must read significant, and
    # null elements must not sit near p ~ 0 en masse
    assert "uncorrected_pvalue_t1" in df.columns
    r2 = df[df["element"] == "r2"].iloc[0]
    assert r2["uncorrected_pvalue_t1"] < 0.05
    assert r2["fwe_pvalue_t1"] < 0.05

    # The planted effect must stand out from the nulls. Asserted by RANK and
    # by the bulk of the null distribution, not by requiring every null to
    # clear 0.05: permutation p-values live on a 1/nshuffles grid and are
    # unseeded, so with 5 nulls at 100 shuffles roughly one run in four had a
    # null land at or below 0.05 by chance and failed a strict comparison.
    # That is the null behaving correctly, not a regression.
    null_p = df[df["element"] != "r2"]["uncorrected_pvalue_t1"]
    assert r2["uncorrected_pvalue_t1"] <= null_p.min()
    assert null_p.median() > 0.05, f"nulls sit near zero en masse: {sorted(null_p)}"


def test_mrclusterstats_end_to_end(stats_inputs):
    derivs, design, contrasts, mask, tmp_path = stats_inputs
    out = tmp_path / "stats_voxel"
    exit_code = main(
        [
            "statistics",
            str(derivs),
            "fnm",
            "tmap",
            str(out),
            "--design",
            str(design),
            "--contrasts",
            str(contrasts),
            "--mask",
            str(mask),
            "--nshuffles",
            "100",
        ]
    )
    assert exit_code == 0
    results = list((out / "results").iterdir())
    assert results, "mrclusterstats produced no output files"
    # output-prefix handling: files must be IN results/, not results-prefixed
    # siblings of it
    assert not list(out.glob("results?*"))
    # all imaging outputs are standardized to NIfTI; mrclusterstats'
    # hardcoded .mif outputs must be converted and removed
    nifti_results = list((out / "results").glob("*.nii.gz"))
    assert any("1mpvalue" in f.name for f in nifti_results)
    assert not list((out / "results").glob("*.mif"))
    assert not list((out / "results").glob("*.mif.gz"))
    pvalue_file = next(f for f in nifti_results if "1mpvalue" in f.name)
    img = nib.load(pvalue_file)
    assert img.shape[:3] == (6, 6, 6)


def test_mrclusterstats_prepare_only_command_sh_converts_to_nifti(stats_inputs):
    # Validates the command.sh conversion block used for the prepare-only/
    # HPC path: run it directly with bash and check the same NIfTI
    # standardization applies.
    import subprocess

    derivs, design, contrasts, mask, tmp_path = stats_inputs
    out = tmp_path / "stats_voxel_prepare"
    exit_code = main(
        [
            "statistics",
            str(derivs),
            "fnm",
            "tmap",
            str(out),
            "--design",
            str(design),
            "--contrasts",
            str(contrasts),
            "--mask",
            str(mask),
            "--nshuffles",
            "100",
            "--prepare-only",
        ]
    )
    assert exit_code == 0
    script = out / "command.sh"
    assert script.is_file()
    subprocess.run(["bash", str(script)], check=True)

    results = list((out / "results").iterdir())
    assert results, "mrclusterstats produced no output files"
    nifti_results = list((out / "results").glob("*.nii.gz"))
    assert any("1mpvalue" in f.name for f in nifti_results)
    assert not list((out / "results").glob("*.mif"))
    assert not list((out / "results").glob("*.mif.gz"))
    pvalue_file = next(f for f in nifti_results if "1mpvalue" in f.name)
    img = nib.load(pvalue_file)
    assert img.shape[:3] == (6, 6, 6)


def test_rerun_with_overwrite(stats_inputs):
    derivs, design, contrasts, _, tmp_path = stats_inputs
    out = tmp_path / "stats_rerun"
    argv = [
        "statistics",
        str(derivs),
        "fd",
        "testatlas",
        str(out),
        "--design",
        str(design),
        "--contrasts",
        str(contrasts),
        "--nshuffles",
        "100",
    ]
    assert main(argv) == 0
    # rerun without --overwrite fails inside MRtrix (existing outputs);
    # with --overwrite it must succeed via -force
    assert main(argv) != 0
    assert main(argv + ["--overwrite"]) == 0


def test_annotated_pvalues_not_all_significant(stats_inputs):
    """Random data at n=8 should not produce uniformly significant FWE p-values."""
    derivs, design, contrasts, _, tmp_path = stats_inputs
    out = tmp_path / "stats_sanity"
    exit_code = main(
        [
            "statistics",
            str(derivs),
            "fd",
            "testatlas",
            str(out),
            "--design",
            str(design),
            "--contrasts",
            str(contrasts),
            "--nshuffles",
            "100",
        ]
    )
    assert exit_code == 0
    df = pd.read_csv(out / "results" / "annotated.tsv", sep="\t")
    fwe_cols = [c for c in df.columns if "fwe" in c.lower() and "pvalue" in c]
    assert fwe_cols
    assert (df[fwe_cols[0]] > 0.05).any()
