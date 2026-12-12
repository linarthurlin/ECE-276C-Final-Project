import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from leader_following.visualization.render import main
from leader_following.visualization.themes import ThemeRegistry
from leader_following.visualization.vis_config import load_vis_config


@pytest.mark.parametrize(
    ("family", "appearance", "name", "canvas", "accent", "forecast"),
    [
        ("solar", "light", "Porcelain Solar", "#F7F7F5", "#E05A1B", "#8B46B0"),
        ("solar", "dark", "Obsidian Solar", "#121211", "#FF944D", "#C98BF2"),
    ],
)
def test_resolved_preset(family, appearance, name, canvas, accent, forecast):
    cfg = load_vis_config(family=family, appearance=appearance)
    assert cfg.theme.display_name == name
    assert cfg.colors.background == canvas
    assert cfg.colors.method_color("proposed_method") == accent
    assert cfg.colors.lead_forecast == forecast
    assert cfg.bev == load_vis_config().bev
    assert cfg.fonts == load_vis_config().fonts
    assert cfg.theme.style == load_vis_config().theme.style
    with pytest.raises(FrozenInstanceError):
        cfg.colors.background = "#000000"


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("background:", "invalid_background:", "missing.*background"),
        ("'#F7F7F5'", "'red'", "background must be"),
        ("display_name:", "invalid_name:", "display_name"),
    ],
)
def test_invalid_yaml_preset_is_rejected(tmp_path, old, new, message):
    preset = Path("configs/themes/solar-light.yaml").read_text(encoding="utf-8")
    (tmp_path / "solar-light.yaml").write_text(preset.replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        ThemeRegistry(tmp_path).resolve("solar", "light")


def test_cli_lists_themes_without_loading_results(capsys):
    assert main(["--list-themes"]) == 0
    themes = json.loads(capsys.readouterr().out)
    assert len(themes) == 2
    assert [theme["display_name"] for theme in themes if theme["default"]] == [
        "Porcelain Solar"
    ]
