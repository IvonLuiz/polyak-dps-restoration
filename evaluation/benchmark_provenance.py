"""Recognize benchmark source fingerprints from previous versions."""

LAUNCHER = "scripts/run_imagenet_benchmark.py"
PROVENANCE_MODULE = "evaluation/benchmark_provenance.py"
CALIBRATED_DPS_HASHES = {
    PROVENANCE_MODULE: "62e02cc01f9a2fc617cb09473a8c0cd346ee9194ad927693274b0bfbcc9487c3",
    "evaluation/imagenet_benchmark.py": "c36d9f8ad19b0c38c4f5ac93d333e2f5a067d4b87e96195eb58879953203cd97",
    "evaluation/imagenet_evaluation.py": "956b97aed490a9b4f7d26d0cd52f7aae17c2afe60c2c279d3e3a066ed3a7c41a",
    "evaluation/imagenet_dps.py": "7019128687d96a4051967df247190dd617ed22e8ad1be1a417f362341680d1a1",
}
LEGACY_SINGLE_SCRIPT_SHA256 = "541d1bcd438a6e8b039efcebea71800edffd05afa9eb905019a9713b090dc30c"
LEGACY_SPLIT_RUNNERS_SHA256 = "548f90eca2533fedfe2eb407d929900930112d0ca5e11ff78feec828320b16e4"
LEGACY_WORKFLOW_FILES = (
    "scripts/imagenet_benchmark.py", "scripts/imagenet_evaluation.py", "scripts/imagenet_reports.py",
)
LEGACY_RUNNER_FILES = (
    "scripts/imagenet_measurement.py", "scripts/run_imagenet_wiener.py",
    "scripts/run_imagenet_dps.py", "scripts/run_imagenet_ddrm.py",
)

# Each entry records the old path and the exact digests on either side of the move.
# A later change to any of these files must not look like the original move.
RELOCATED_FILES = {
    "scripts/run_imagenet_benchmark.py": (
        "scripts/run_imagenet_benchmark.py",
        "fa82ac12d2d88166c44ecd39e24f63a79ee0e06135db461ee464f9f4c241f697",
        "d6beff84d9efb82f6d43a5f4968bb4ba5c92366783e8450353046ae2889aaff2",
    ),
    "data_preparation/prepare_imagenet_noisy.py": (
        "scripts/prepare_imagenet_noisy.py",
        "1fa76288c02e10da7f1acfcc031353eebac1835c1791de7c8a1630c80fe5cb8b",
        "9e5e29adec17ff4f4a31abbca2fc8d6fe555e26df7d63e4145a2c430644e0e80",
    ),
    "ddrm_baseline.py": (
        "ddrm_baseline.py",
        "2bf7496caf76ba1eb438e552c70603d6caa30caafe5e01db6ab47d8612400fdb",
        "8b4712e4940d3636c98dfe2c9740487c7e94a4a5590aa4f09cbf2e41a0336980",
    ),
    "evaluation/imagenet_benchmark.py": (
        "scripts/imagenet_benchmark.py",
        "377e9d72d84093071c46d4ed86f6fd9728d4c50d91fca6231ab2d2d009fd63ef",
        "c36d9f8ad19b0c38c4f5ac93d333e2f5a067d4b87e96195eb58879953203cd97",
    ),
    "evaluation/imagenet_evaluation.py": (
        "scripts/imagenet_evaluation.py",
        "17cb43362e1e2eef2192e677aeaf84e965cf4281f23fb91cb28b0144804f3d23",
        "956b97aed490a9b4f7d26d0cd52f7aae17c2afe60c2c279d3e3a066ed3a7c41a",
    ),
    "evaluation/imagenet_reports.py": (
        "scripts/imagenet_reports.py",
        "11ca74814c612796340daede51d4bc54478f4e11fbbe23bef18798e2af2408fe",
        "4c2b1b5106491043e26cf4297c50818de3410f6f8b33c92f0cecf13e5eb2f9cf",
    ),
    "evaluation/imagenet_measurement.py": (
        "scripts/imagenet_measurement.py",
        "a6896df2a16cdda8503b78fea1ae685594a0d399f697124cf9bd03df8dc342de",
        "a6896df2a16cdda8503b78fea1ae685594a0d399f697124cf9bd03df8dc342de",
    ),
    "evaluation/imagenet_wiener.py": (
        "scripts/run_imagenet_wiener.py",
        "b5b367307e127e0321224505eded5fe48630040f59d404e66b8bc933b463e07f",
        "faedb51cfa4b958e3c6b4348a837850867d0406d1b9bfff57dfb2f32d3065804",
    ),
    "evaluation/imagenet_dps.py": (
        "scripts/run_imagenet_dps.py",
        "67bde350adf6d59612d72b38c18f6b148f8c71f342d1d416d3c07fd80cb62948",
        "7019128687d96a4051967df247190dd617ed22e8ad1be1a417f362341680d1a1",
    ),
    "evaluation/imagenet_ddrm.py": (
        "scripts/run_imagenet_ddrm.py",
        "727ef8fa8499fafe4ee88a31e94bd674e7a4178f3c29bdc3205e2b78fac8ce8b",
        "3f5342b0acb20247d5b04ba875d6c065e3190a7cdce2b00ac0a5097d2dc8949c",
    ),
}


def compatible_implementation_hashes(current):
    """Yield earlier fingerprints that match this exact reorganization."""
    previous = current.copy()
    previous.pop(PROVENANCE_MODULE, None)
    for path, (old_path, old_digest, moved_digest) in RELOCATED_FILES.items():
        if current.get(path) != moved_digest:
            return
        del previous[path]
        previous[old_path] = old_digest

    yield previous

    # Preserve the two layouts already supported before the package split.
    for launcher_digest, added_files in (
        (LEGACY_SINGLE_SCRIPT_SHA256, (*LEGACY_WORKFLOW_FILES, *LEGACY_RUNNER_FILES)),
        (LEGACY_SPLIT_RUNNERS_SHA256, LEGACY_WORKFLOW_FILES),
    ):
        earlier = {path: digest for path, digest in previous.items() if path not in added_files}
        earlier[LAUNCHER] = launcher_digest
        yield earlier


def calibrated_dps_implementation_hashes(current):
    """Yield the fingerprints that used per-noise-level DPS calibration."""
    previous = {**current, **CALIBRATED_DPS_HASHES}
    yield previous
    yield from compatible_implementation_hashes(previous)
