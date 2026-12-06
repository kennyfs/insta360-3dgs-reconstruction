"""Where the current site's files are: $SITE_DIR, else REPO/sites/$SITE, else REPO/sites/<name in REPO/.site>, else toyosato."""
import os

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def site_name():
    if os.environ.get("SITE"):
        return os.environ["SITE"]
    try:
        return open(os.path.join(REPO, ".site")).read().strip() or "toyosato"
    except OSError:
        return "toyosato"


def site_dir():
    return os.environ.get("SITE_DIR") or os.path.join(REPO, "sites", site_name())


def site_file(*parts):
    """e.g. site_file("data_inventory", "videos.json")"""
    return os.path.join(site_dir(), *parts)
