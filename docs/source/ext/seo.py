"""
Search metadata: page titles, descriptions, robots rules and JSON-LD.

Covers what a page cannot set with ``.. meta::``, such as the generated API
pages, the blog listing and structured data.
"""

from html import escape, unescape
import importlib
import inspect
import json
from pathlib import PurePosixPath
import re
import textwrap
from urllib.parse import urljoin

from docutils import nodes
from sphinx_gallery.directives import imgsgnode

# Generated listings, of no value in search results.
NOINDEX = re.compile(
    r"(search|genindex|py-modindex|_modules/.*|blog/.*|(.*/)?sg_execution_times)$"
)

DESCRIPTIONS = {
    "blog": (
        "News from the FURY project: release announcements, tutorials and "
        "Google Summer of Code progress reports."
    ),
    "reference/index": (
        "API reference for FURY, the Python library for 3D scientific "
        "visualization: actors, windows, UI, animation, materials and I/O."
    ),
}


def plain_text(html):
    """
    Strip tags and entities from a rendered title.

    Parameters
    ----------
    html : str
        Title as rendered by Sphinx.

    Returns
    -------
    str
        Title as plain text.
    """
    return unescape(re.sub(r"<[^>]+>", "", html)).strip()


def module_description(module_name):
    """
    Describe an API page from the first paragraph of its module docstring.

    Parameters
    ----------
    module_name : str
        Dotted name of a FURY module.

    Returns
    -------
    str
        Description for search results.
    """
    doc = inspect.getdoc(importlib.import_module(module_name)) or ""
    summary = " ".join(doc.strip().split("\n\n")[0].split())
    return f"{summary} API reference for {module_name}, part of FURY.".strip()


def breadcrumb_data(page_url, home_url, title, parents):
    """
    Build the breadcrumb trail of a page as schema.org data.

    Parameters
    ----------
    page_url : str
        Absolute URL of the page.
    home_url : str
        Absolute URL of the homepage.
    title : str
        Title of the page.
    parents : list of dict
        Parent pages, with a ``title`` and a ``link`` relative to the page.

    Returns
    -------
    dict
        A ``BreadcrumbList``.
    """
    trail = [("FURY", home_url)]
    trail += [(plain_text(p["title"]), urljoin(page_url, p["link"])) for p in parents]
    trail.append((title, page_url))
    return {
        "@context": "https://schema.org",
        "@type": "BreadcrumbList",
        "itemListElement": [
            {"@type": "ListItem", "position": i, "name": name, "item": url}
            for i, (name, url) in enumerate(trail, start=1)
        ],
    }


def post_data(page_url, title, post):
    """
    Describe a blog post as schema.org data.

    Parameters
    ----------
    page_url : str
        Absolute URL of the post.
    title : str
        Title of the post.
    post : ablog.blog.Post
        The post, with its dates and authors.

    Returns
    -------
    dict
        A ``BlogPosting``.
    """
    data = {
        "@context": "https://schema.org",
        "@type": "BlogPosting",
        "headline": title,
        "url": page_url,
        "datePublished": post.date.date().isoformat(),
        "publisher": {"@type": "Organization", "name": "FURY"},
    }
    # Posts without an update date repeat their publication date here.
    if post.update and post.update > post.date:
        data["dateModified"] = post.update.date().isoformat()
    if post.author:
        data["author"] = [{"@type": "Person", "name": str(a)} for a in post.author]
    return data


def json_ld(data):
    """
    Render schema.org data as a script tag.

    Parameters
    ----------
    data : dict
        The data to embed.

    Returns
    -------
    str
        A script tag that is safe to place in the page head.
    """
    content = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    return f'<script type="application/ld+json">{content}</script>\n'


def written_description(doctree):
    """
    Find the description a page sets with ``.. meta::``.

    Parameters
    ----------
    doctree : docutils.nodes.document or None
        Parsed page, or None for pages made from a template alone.

    Returns
    -------
    str or None
        The description, if the page has one.
    """
    if doctree is None:
        return None
    for node in doctree.findall(nodes.meta):
        if node.get("name") == "description":
            return node["content"]
    return None


def example_description(doctree):
    """
    Describe a gallery example with its first paragraph.

    Sphinx-Gallery opens each page with a note about the download links, and
    sphinxext.opengraph would carry on into the source code.

    Parameters
    ----------
    doctree : docutils.nodes.document
        Parsed page.

    Returns
    -------
    str or None
        Description for search results, if the example has an introduction.
    """
    for node in doctree.findall(nodes.paragraph):
        if not isinstance(node.parent, nodes.section):
            continue
        return textwrap.shorten(node.astext(), width=200, placeholder="...")
    return None


def example_image(doctree):
    """
    Find the first still picture rendered by a gallery example.

    Sphinx-Gallery has its own image node, which sphinxext.opengraph skips.
    GIFs are left out, as releases move them away from the docs site.

    Parameters
    ----------
    doctree : docutils.nodes.document or None
        Parsed page, or None for pages made from a template alone.

    Returns
    -------
    str or None
        Path of the picture from the root of the site, if there is one.
    """
    if doctree is None:
        return None
    for node in doctree.findall(imgsgnode):
        path = PurePosixPath(node["uri"])
        if path.suffix == ".png":
            return f"_images/{path.name}"
    return None


def add_description(app, pagename, templatename, context, doctree):
    """
    Set the title, descriptions, preview image and robots rule of a page.

    Parameters
    ----------
    app : sphinx.application.Sphinx
        The running build.
    pagename : str
        Name of the page, without its extension.
    templatename : str
        Template used for the page.
    context : dict
        Template variables, updated in place.
    doctree : docutils.nodes.document or None
        Parsed page, or None for pages made from a template alone.
    """
    tags = ""
    if NOINDEX.match(pagename):
        tags += '<meta name="robots" content="noindex">\n'

    description = DESCRIPTIONS.get(pagename)
    if re.match(r"reference/fury(\.|$)", pagename):
        module_name = pagename.removeprefix("reference/")
        context["title"] = module_name
        description = module_description(module_name)
    elif re.match(r"auto_examples/.+/viz_", pagename) and doctree is not None:
        description = example_description(doctree)

    if description:
        tags += f'<meta name="description" content="{escape(description)}">\n'
        if doctree is None:
            # sphinxext.opengraph skips pages made from a template alone.
            page = app.builder.get_target_uri(pagename)
            open_graph = {
                "og:title": plain_text(context["title"]),
                "og:type": "website",
                "og:url": urljoin(app.config.html_baseurl, page),
                "og:description": description,
                "og:image": app.config.ogp_image,
                "og:image:alt": app.config.ogp_image_alt,
            }
            for name, content in open_graph.items():
                tags += f'<meta property="{name}" content="{escape(content)}">\n'
            tags += "".join(f"{tag}\n" for tag in app.config.ogp_custom_meta_tags)

    # Fields read by sphinxext.opengraph, which runs after this handler.
    fields = {}
    if preview := description or written_description(doctree):
        fields["og:description"] = preview
    if re.match(r"auto_examples/(.+/)?index$", pagename):
        # The first image of a gallery listing is a small thumbnail.
        fields["og:image"] = app.config.ogp_image
        fields["og:image:alt"] = app.config.ogp_image_alt
    elif image := example_image(doctree):
        fields["og:image"] = urljoin(app.config.html_baseurl, image)
        fields["og:image:alt"] = f"{plain_text(context['title'])}, rendered with FURY"
    if fields:
        context["meta"] = {**(context.get("meta") or {}), **fields}

    context["metatags"] = context.get("metatags", "") + tags


def add_structured_data(app, pagename, templatename, context, doctree):
    """
    Add breadcrumbs, and the details of a blog post, as JSON-LD.

    Parameters
    ----------
    app : sphinx.application.Sphinx
        The running build.
    pagename : str
        Name of the page, without its extension.
    templatename : str
        Template used for the page.
    context : dict
        Template variables, updated in place.
    doctree : docutils.nodes.document or None
        Parsed page, or None for pages made from a template alone.
    """
    # The homepage describes itself in _templates/home.html.
    if doctree is None or pagename == app.config.root_doc:
        return

    base_url = app.config.html_baseurl
    page_url = urljoin(base_url, app.builder.get_target_uri(pagename))
    title = plain_text(context["title"])
    parents = context.get("parents") or []
    context["metatags"] += json_ld(breadcrumb_data(page_url, base_url, title, parents))
    post = context["ablog"][pagename] if pagename in context["ablog"] else None
    if post and post.published:
        context["metatags"] += json_ld(post_data(context["pageurl"], title, post))


def setup(app):
    """
    Register the extension.

    Parameters
    ----------
    app : sphinx.application.Sphinx
        The running build.

    Returns
    -------
    dict
        Extension metadata.
    """
    # Run before sphinxext.opengraph, which fills in what is still missing.
    app.connect("html-page-context", add_description, priority=400)
    # Run after ablog, which adds the blog to the context.
    app.connect("html-page-context", add_structured_data, priority=600)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
