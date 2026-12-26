"""The `color` Names the Color Match test bodies read pack names through (tests/names.py)."""
from names import Names, refs

color = Names("color", {
    **refs("pipelines.color_match", "color_match", "METHODS"),
    **refs("nodes.color_match", "BCVColorMatch"),
})
