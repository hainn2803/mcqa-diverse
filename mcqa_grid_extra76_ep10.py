from pathlib import Path
import mcqa_grid_3objects as grid

path = Path(grid.__file__)
source = path.read_text()

assert "cache_dir=dest/'cache'" in source

source = source.replace(
    "cache_dir=dest/'cache'",
    "cache_dir=dest/'cache_ep10'"
)

source = source.replace(
    "common = reuse_training_code_identity(dest, common)",
    "pass"
)

source = source.replace(
    "dest/'cache_stats.json'",
    "dest/'cache_stats_ep10.json'"
)

exec(compile(source, str(path), "exec"), grid.__dict__)
grid.main()
