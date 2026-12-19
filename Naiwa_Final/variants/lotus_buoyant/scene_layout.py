"""Files shared by the trial builder, private review and release checks."""

SOURCE_DIRS = (
    "dynamics", "fluid", "geometry", "rendering", "film",
    "checks", "measurements", "benchmarks", "cluster", "tests",
)


def source_files(scene):
    """List program files only. Never descend into generated work or caches."""
    for directory in (scene, *(scene / name for name in SOURCE_DIRS)):
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.suffix in {".py", ".cpp", ".cmd", ".sbatch"}:
                yield path
