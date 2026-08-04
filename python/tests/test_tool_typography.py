"""Mechanical consistency checks on the three local tools' type layer.

The batch launcher, the review tool and the tripwire editor share one
stylesheet of fonts and tokens (tools/_shared/static/type.css) and each assigns
its own selectors to the roles that file documents. That arrangement is only
worth anything if it holds, and the ways it stops holding are mechanical:

 - a role asks for a weight nobody vendored a file for, so the browser
   SYNTHESISES it by smearing the stems (glaring on a monospace face, and the
   actual bug that prompted vendoring Medium and SemiBold rather than just
   Regular);
 - a stylesheet reaches past the tokens for a raw `font-size: 13px`, which is
   how three tools ended up with five different ideas of "small" the first
   time;
 - a template links its own sheet before the shared one, so every var() in it
   resolves to nothing.

None of these are visible in a diff review and all three are one grep. Nothing
here checks that the design is GOOD - only that it's applied.
"""

import re
from pathlib import Path

import pytest

_PYTHON_DIR = Path(__file__).resolve().parent.parent
_SHARED_STATIC = _PYTHON_DIR / "tools" / "_shared" / "static"
_TYPE_CSS = _SHARED_STATIC / "type.css"

# (tool stylesheet, template) for each tool that takes the shared type layer.
_TOOLS = [
    (
        _PYTHON_DIR / "tools" / "run_launcher" / "static" / "launcher.css",
        _PYTHON_DIR / "tools" / "run_launcher" / "templates" / "launcher.html",
    ),
    (
        _PYTHON_DIR / "tools" / "review_tool" / "static" / "review.css",
        _PYTHON_DIR / "tools" / "review_tool" / "templates" / "review.html",
    ),
    (
        _PYTHON_DIR / "tools" / "profile_editor" / "static" / "editor.css",
        _PYTHON_DIR / "tools" / "profile_editor" / "templates" / "editor.html",
    ),
]

_TOOL_CSS = [css for css, _ in _TOOLS]


def _strip_comments(css):
    return re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)


@pytest.mark.parametrize("css_path", _TOOL_CSS, ids=lambda p: p.name)
def test_every_font_size_comes_from_a_token(css_path):
    """A raw px/em/rem font-size anywhere in a tool sheet means that element
    has opted out of the scale, which is exactly the drift this replaced."""
    css = _strip_comments(css_path.read_text())
    sizes = re.findall(r"font-size:\s*([^;}]+)", css)
    assert sizes, f"{css_path.name} sets no font-size at all - did it get gutted?"
    offenders = [s.strip() for s in sizes if not s.strip().startswith("var(--text-")]
    assert not offenders, f"{css_path.name} sets font-size outside the scale: {offenders}"


@pytest.mark.parametrize("css_path", _TOOL_CSS, ids=lambda p: p.name)
def test_every_font_family_comes_from_a_token(css_path):
    """Same argument for the two families. The one legitimate exception is a
    `var(--font-...)` reset on <button>, which doesn't inherit font-family -
    that still goes through the token."""
    css = _strip_comments(css_path.read_text())
    families = re.findall(r"font-family:\s*([^;}]+)", css)
    offenders = [f.strip() for f in families if not f.strip().startswith("var(--font-")]
    assert not offenders, f"{css_path.name} sets font-family outside the tokens: {offenders}"


def test_every_weight_a_tool_asks_for_has_a_real_font_file():
    """The one that actually bit: with only a 400 face on hand the browser fakes
    500/600 by thickening the outline, which on IBM Plex Mono is obvious. Checked
    family-agnostically - a role can be reassigned between sans and mono, so
    every used weight must exist for BOTH families, not just the one it happens
    to be paired with today."""
    type_css = _TYPE_CSS.read_text()

    # --fw-medium: 500  ->  {"--fw-medium": "500"}
    declared = dict(re.findall(r"(--fw-[\w-]+):\s*(\d+)\s*;", type_css))
    assert declared, "type.css declares no --fw-* weight tokens"

    used = set()
    for css_path in _TOOL_CSS:
        used |= set(re.findall(r"var\((--fw-[\w-]+)\)", _strip_comments(css_path.read_text())))
    assert used, "no tool stylesheet references a weight token"

    unknown = used - set(declared)
    assert not unknown, f"tool stylesheets use undeclared weight tokens: {unknown}"

    # Each @font-face block's family + weight.
    faces = set()
    for block in re.findall(r"@font-face\s*\{(.*?)\}", type_css, flags=re.DOTALL):
        family = re.search(r'font-family:\s*"([^"]+)"', block)
        weight = re.search(r"font-weight:\s*(\d+)", block)
        assert family and weight, f"@font-face block missing family/weight: {block[:80]}"
        faces.add((family.group(1), weight.group(1)))

    families = {family for family, _ in faces}
    assert len(families) == 2, f"expected a sans/mono pair, found {families}"

    missing = [
        (family, declared[token])
        for token in sorted(used)
        for family in sorted(families)
        if (family, declared[token]) not in faces
    ]
    assert not missing, (
        "weights used by a role with no @font-face to back them (the browser "
        f"would synthesise these): {missing}"
    )


def test_every_vendored_font_file_referenced_by_type_css_exists():
    """A typo'd or unvendored url() fails silently: `local()` comes first in
    every src, so it renders correctly on the machine that has IBM Plex
    installed and falls back to Menlo/Helvetica everywhere else."""
    urls = re.findall(r'url\("([^"]+)"\)', _TYPE_CSS.read_text())
    assert urls, "type.css references no font files"
    missing = [u for u in urls if not (_SHARED_STATIC / u).exists()]
    assert not missing, f"type.css points at files that aren't there: {missing}"


@pytest.mark.parametrize(
    "css_path,template_path", _TOOLS, ids=lambda p: Path(p).stem if isinstance(p, Path) else p
)
def test_template_links_the_shared_type_layer_first(css_path, template_path):
    """Every var() in a tool sheet resolves against type.css, so type.css has to
    be linked ahead of it - otherwise sizes, weights and both families all fall
    back to browser defaults, silently."""
    html = template_path.read_text()
    assert "/shared/type.css" in html, f"{template_path.name} doesn't link the shared type layer"
    assert html.index("/shared/type.css") < html.index(css_path.name), (
        f"{template_path.name} links {css_path.name} before /shared/type.css"
    )
