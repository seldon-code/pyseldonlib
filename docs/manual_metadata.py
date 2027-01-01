"""Search and sharing metadata for the HTML manual."""

import html
import json
import re
import shutil
from pathlib import Path
from xml.etree import ElementTree as ET

BASE = "https://seldon-code.github.io/pyseldonlib/"
PREVIEW = BASE + "_static/preview.png"
SUMMARIES = {
    "index": (
        "Build a network and simulate how opinions change under DeGroot, "
        "Deffuant and activity-driven models using the Seldon Python bindings."
    ),
    "install": (
        "Install the Seldon Python bindings and their build dependencies, then "
        "check that Python can import pyseldonlib."
    ),
    "quickstart": (
        "Set up a network and run a first opinion dynamics calculation with "
        "the Seldon Python bindings."
    ),
    "examples/degrootmodel": (
        "Follow a DeGroot calculation in Python, set the convergence tolerance "
        "and examine the opinions on a network."
    ),
    "examples/network": (
        "Create a network for a Seldon simulation and inspect its connections "
        "from Python."
    ),
}


# Keep the published DOIs in the bibliography and in the link text. The
# publisher redirects block some readers, so link to the indexed articles.
ARTICLE_PAGES = {
    "10.1080/01621459.1974.10480137": "https://www.jstor.org/stable/2285509",
    "10.1142/S0219525900000078": (
        "https://ideas.repec.org/a/wsi/acsxxx/v03y2000i01n04ns0219525900000078.html"
    ),
}


def describe(app, pagename, templatename, context, doctree):
    """Use the page title without any HTML from a code or math role."""
    if "body" in context:
        body = context["body"]
        for doi, url in ARTICLE_PAGES.items():
            body = body.replace(f'href="https://doi.org/{doi}"', f'href="{url}"')
        context["body"] = body
    text = context.get("title") or pagename.rsplit("/", 1)[-1]
    title = " ".join(html.unescape(re.sub(r"<[^>]*>", "", text)).split())
    label = title if pagename == "index" else f"{title} | PySeldonlib"
    summary = SUMMARIES.get(pagename)
    if not summary:
        summary = f"{title} in the PySeldonlib Python reference for opinion dynamics on networks."
    url = context.get("pageurl") or BASE + app.builder.get_target_uri(pagename)
    fields = {
        "description": summary,
        "og:url": url,
        "og:title": label,
        "og:type": "website",
        "og:description": summary,
        "og:image": PREVIEW,
        "og:image:width": "1200",
        "og:image:height": "630",
        "og:image:alt": "Connected nodes in a Seldon network",
        "twitter:card": "summary_large_image",
        "twitter:title": label,
        "twitter:description": summary,
        "twitter:image": PREVIEW,
    }
    tags = [
        context.get("metatags", ""),
        '<meta name="color-scheme" content="light dark">',
        '<link rel="service-doc" href="https://seldon-code.github.io/pyseldonlib/llms.txt">',
    ]
    for key, value in fields.items():
        attr = "property" if key.startswith("og:") else "name"
        tags.append(f'<meta {attr}="{key}" content="{html.escape(value, quote=True)}">')
    if pagename == "index":
        record = {
            "@context": "https://schema.org",
            "@type": "SoftwareSourceCode",
            "name": "PySeldonlib",
            "url": BASE,
            "image": PREVIEW,
            "description": SUMMARIES["index"],
            "programmingLanguage": "Python",
            "codeRepository": "https://github.com/seldon-code/pyseldonlib",
        }
        tags.append(f'<script type="application/ld+json">{json.dumps(record)}</script>')
    context["metatags"] = "\n".join(tags)


def sitemap(app, exception):
    """Only advertise pages in the current manual, even on incremental builds."""
    if exception is not None or app.builder.name != "html":
        return
    # The theme copies an internal Jinja template alongside its bundles.
    # Keep it with the build intermediates, outside the published manual.
    template = Path(app.outdir) / "_static" / "webpack-macros.html"
    if template.exists() and "{% macro " in template.read_text(encoding="utf-8"):
        template.replace(Path(app.outdir).parent / template.name)
    tree = ET.Element("urlset", xmlns="http://www.sitemaps.org/schemas/sitemap/0.9")
    for name in sorted(app.env.found_docs):
        uri = app.builder.get_target_uri(name)
        if (Path(app.outdir) / uri).is_file():
            ET.SubElement(ET.SubElement(tree, "url"), "loc").text = BASE + uri
    ET.ElementTree(tree).write(
        Path(app.outdir) / "sitemap.xml", encoding="utf-8", xml_declaration=True
    )
    wk_src = Path(app.confdir) / ".well-known"
    if wk_src.is_dir():
        shutil.copytree(wk_src, Path(app.outdir) / ".well-known", dirs_exist_ok=True)
    (Path(app.outdir) / ".nojekyll").touch()


def setup(app):
    app.connect("html-page-context", describe)
    app.connect("build-finished", sitemap)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
