"""Classify person detections as real humans vs drawn/printed figures (anime standees, posters, figurines) with CLIP."""
import os

import numpy as np
import torch

PROMPTS = {
    "real": ["a photo of a real person", "a photo of a tourist", "a photo of a man", "a photo of a woman",
             "a blurry photo of a person walking", "a photo of a person's arm and hand"],
    "fake": ["a cardboard cutout of an anime character", "an anime illustration", "a poster of an anime girl",
             "a cartoon drawing of a person", "a figurine of an anime character", "a printed picture of a person",
             "a mannequin"],
}


# v2 (2026-12-01): v1 missed real people seen from behind / seated at tables (p_real 0.05-0.3) and the
# photographer's companions; added those as "real", and photo prints of faces as "fake".
PROMPTS_V2 = {
    "real": PROMPTS["real"] + ["a photo of a person seen from behind", "a photo of a person sitting at a table",
                               "a photo of the back of a person in a shirt", "a photo of people sitting in a cafe"],
    "fake": PROMPTS["fake"] + ["a printed photograph of a face on display", "a framed photo on a shelf",
                               "a photo print of a woman", "a book cover with a face"],
}


# v3 (2026-12-01, Kaigake): almost no visitors there, so most YOLO hits (conf >= 0.2) are NOT people at all: furniture,
# bags, tools, a blue tarp, plush toys and anime standees in the club room. v1/v2 only asked "real person vs drawn figure",
# so any non-person crop that looked photographic scored ~1.0. v3 adds non-person classes on the "fake" side, so p_real
# means P(real person) among person, figure AND object hypotheses.
PROMPTS_V3 = {
    "real": PROMPTS_V2["real"] + ["a photo of a person with a backpack", "a photo of a person's legs and shoes"],
    "fake": PROMPTS_V2["fake"] + [
        "a stuffed toy", "a plush doll of an anime character", "a life-size cardboard standee of an anime girl",
        "an acrylic stand of an anime character", "a photo of furniture", "a photo of a wooden chair",
        "a photo of a desk", "a photo of a bag", "a photo of a backpack on the floor", "a photo of a tool",
        "a photo of boxes and clutter", "a photo of a blue tarp", "a photo of a wall", "a photo of a window",
        "a photo of a shelf with objects", "a blurry photo of objects in a room", "a photo of clothes on a hanger",
        "a photo of a wooden sculpture", "a photo of a doorway", "a photo of a ceiling", "a photo of a floor"],
}


class RealPersonClassifier:
    def __init__(self, model="ViT-B-32", pretrained="laion2b_s34b_b79k", cache=None, prompts=None, device="cpu"):
        import open_clip
        cache = cache or os.path.join(os.environ.get("T", "/tmp"), "models", "open_clip")
        self.model, _, self.pre = open_clip.create_model_and_transforms(model, pretrained=pretrained, cache_dir=cache)
        self.device = device
        self.model = self.model.to(device).eval()
        tok = open_clip.get_tokenizer(model)
        pr = prompts or PROMPTS
        texts = pr["real"] + pr["fake"]
        with torch.no_grad():
            t = self.model.encode_text(tok(texts).to(device))
        self.t = t / t.norm(dim=-1, keepdim=True)
        self.n_real = len(pr["real"])

    @torch.no_grad()
    def p_real(self, crops_rgb):
        """crops_rgb: list of HxWx3 uint8 RGB arrays -> np.array of P(real)"""
        if not crops_rgb:
            return np.zeros(0)
        from PIL import Image
        x = torch.stack([self.pre(Image.fromarray(c)) for c in crops_rgb]).to(self.device)
        f = self.model.encode_image(x)
        f = f / f.norm(dim=-1, keepdim=True)
        logits = 100.0 * f @ self.t.T
        p = logits.softmax(-1)
        return p[:, :self.n_real].sum(-1).float().cpu().numpy()


def crop(img, box, margin=0.15):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    x0, y0 = max(0, int(x0 - margin * w)), max(0, int(y0 - margin * h))
    x1, y1 = min(img.shape[1], int(x1 + margin * w)), min(img.shape[0], int(y1 + margin * h))
    return img[y0:y1, x0:x1]
