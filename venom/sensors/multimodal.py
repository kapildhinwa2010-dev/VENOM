"""Vision-language host mapping (#92 of the 100-feature plan).

VENOM's attach surface hooks a TEXT backbone. Most open VLMs (LLaVA-style)
are exactly that: a text model with a vision tower bolted on via a small
projector. This module finds the three pieces and names the text backbone
so the STANDARD attach (`venom attach` / `fingerprint_universal`) works
unchanged on it.

What it is: a structural map of a multimodal wrapper, measured by walking
the module tree.

What it is NOT: image understanding. No image encoder is run, no processor
is wrapped; the vision tower is located and LEFT ALONE.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

_TEXT_HINTS = ("language_model", "text_model", "model", "lm")
_VISION_HINTS = ("vision_tower", "vision_model", "visual", "image_encoder")
_PROJECTOR_HINTS = ("multi_modal_projector", "mm_projector", "projector",
                    "merger", "connector")


def _match(children: List[tuple], hints) -> Optional[str]:
    for name, _mod in children:
        low = name.lower()
        if any(h in low for h in hints):
            return name
    return None


def vlm_map(model) -> Dict[str, Any]:
    """Locate text backbone / vision tower / projector in a host.

    The text backbone candidate is reported ATTACHABLE only when
    `discover_blocks` can find a block list inside it - the standard VENOM
    attach path then works unchanged.
    """
    if model is None:
        return {"ok": False, "error": "model_required"}
    from venom.core.discovery import discover_blocks

    children = list(model.named_children())
    text_name = _match(children, _TEXT_HINTS)
    vision_name = _match(children, _VISION_HINTS)
    proj_name = _match(children, _PROJECTOR_HINTS)

    attachable = False
    if text_name is not None:
        attachable = discover_blocks(getattr(model, text_name)) is not None \
            or discover_blocks(model) is not None

    out: Dict[str, Any] = {
        "ok": True,
        "looks_multimodal": vision_name is not None,
        "text_backbone": text_name,
        "vision_tower": vision_name,
        "projector": proj_name,
        "text_backbone_attachable": attachable,
        "what_it_is": "a structural map measured by module names + discovery",
        "what_it_is_not": "image understanding - the vision tower is located, "
                          "not loaded or run",
    }
    if vision_name is not None and not attachable:
        out["note"] = "found_but_not_attachable"
    return out
