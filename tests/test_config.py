from pathlib import Path

from mhc2_plm.config import load_config


def test_all_configs_resolve_inside_bundle() -> None:
    bundle = Path(__file__).resolve().parents[1]
    for path in sorted((bundle / "configs").glob("*.toml")):
        config = load_config(path)
        assert config.bundle_root == bundle
        assert config.data.root.is_absolute()
        if config.data.eval_exclude is not None:
            assert config.data.eval_exclude.is_absolute()
        assert config.run.output_dir.is_absolute()
        if config.run.init_checkpoint is not None:
            assert config.run.init_checkpoint.is_absolute()
        assert config.model.cache_dir == bundle / "models" / "huggingface"
