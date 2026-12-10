"""Build the single-file, offline version of the CONSOB slide deck."""

from base64 import b64encode
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "presentazione_consob.html.in"
TARGET = ROOT / "presentazione_consob.html"
MEDIA_TYPES = {".ttf": "font/ttf"}


def bundle_css(path: Path) -> str:
    """Inline local font assets and remove build-only source map references."""
    css = path.read_text(encoding="utf-8")

    def as_data_uri(match: re.Match[str]) -> str:
        asset = (path.parent / match["path"]).resolve()
        encoded = b64encode(asset.read_bytes()).decode("ascii")
        return f'url("data:{MEDIA_TYPES[asset.suffix]};base64,{encoded}")'

    css = re.sub(r'url\(["\'](?P<path>\.\./assets/[^"\']+)["\']\)', as_data_uri, css)
    return re.sub(r"/\*[#@]\s*sourceMappingURL=.*?\*/", "", css)


def render() -> str:
    """Expand the template with the checked-in local presentation runtime."""
    vendor = ROOT / "vendor" / "reveal"
    runtime = (vendor / "reveal.js").read_text(encoding="utf-8")
    runtime = re.sub(r"(?m)^\s*//[#@]\s*sourceMappingURL=.*$", "", runtime)
    assert "</script" not in runtime.lower(), "Escape the inline script before bundling"
    css = "\n".join(bundle_css(vendor / name) for name in ("reset.css", "reveal.css"))
    source = SOURCE.read_text(encoding="utf-8")
    for key, value in {
        "@@REVEAL_CSS@@": css,
        "@@THEME_CSS@@": bundle_css(ROOT / "css" / "consob-theme.css"),
        "@@REVEAL_JS@@": runtime,
    }.items():
        assert source.count(key) == 1, f"Expected one template marker {key}"
        source = source.replace(key, value)
    return source


if __name__ == "__main__":
    output = render()
    TARGET.write_text(output, encoding="utf-8")
    print(f"{TARGET} ({len(output.encode('utf-8')):,} bytes)")
