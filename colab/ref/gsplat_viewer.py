"""stub: training runs with --disable_viewer"""
from nerfview import RenderTabState
class GsplatRenderTabState(RenderTabState): pass
class GsplatViewer:
    def __init__(self, *a, **k): raise RuntimeError("gsplat_viewer stub: use --disable_viewer")
