"""SigLIP2 and DINOv2 comparison backbones (Section 2.3 of the paper).

Drop-in replacements for the Qwen3-VL vision path of the QVE training scripts. Only the backbone
changes; data, splits, seeds, augmentation, optimizer, epochs, selection and metrics are the QVE code.

SigLIP2 (control for the additional multimodal training of QVE)
  * google/siglip2-so400m-patch16-naflex, attention-pooling (MAP) head removed
  * images keep their aspect ratio; `--max_num_patches` matches QVE's patch budget
    (336 on Kvasir / PAD-UFES-20, 196 on MedMNIST, 560 on OCT Liver)
  * readout: masked mean of the final-layer patch tokens -> [B, 1152]
  * google/siglip2-so400m-patch16-384 (fixed resolution, Appendix A.4) is loaded into the NaFlex
    architecture, so it receives exactly the same inputs

DINOv2 (web-scale reference pretrained without language)
  * facebook/dinov2-large (ViT-L/14, no register tokens)
  * every image is resized (bicubic, no crop, ImageNet mean/std) to one fixed height x width per dataset
    with about QVE's pixel count: 266x336 Kvasir, 294x294 PAD-UFES-20, 224x224 MedMNIST, 448x322 OCT Liver
  * readout: mean of the final patch tokens (main) or the class token (`--readout cls`, Appendix A.4)

The collate functions return the (pixel_values, aux, labels, paths) tuple the QVE training loops expect;
for SigLIP2, `aux` packs the spatial shapes and the patch validity mask into one LongTensor.
"""
import numpy as np
import torch
from transformers import AutoImageProcessor, Dinov2Config, Dinov2Model, Siglip2VisionConfig, Siglip2VisionModel

SIGLIP2_ID = "google/siglip2-so400m-patch16-naflex"
DINOV2_ID = "facebook/dinov2-large"
BACKBONES = ("siglip2", "dinov2")


# =============================================================================
# SigLIP2
# =============================================================================
FIXED_RES_IDS = {"google/siglip2-so400m-patch16-384": 576, "google/siglip2-so400m-patch16-512": 1024}


def _fixed_res_into_naflex(model_id: str, num_patches: int):
    """Load a fixed-resolution SigLIP2 checkpoint into the NaFlex architecture: identical blocks;
    Conv2d patch embedding -> (ph, pw, c) linear; the 24x24 (or 32x32) position table is resized per
    image exactly as NaFlex does (equal to the original model at its native size, rel. error 2e-6)."""
    from transformers import AutoModel
    src = AutoModel.from_pretrained(model_id, torch_dtype=torch.float32).vision_model
    sd = {k: v for k, v in src.state_dict().items() if not k.startswith("head.")}
    pe = sd["embeddings.patch_embedding.weight"]
    sd["embeddings.patch_embedding.weight"] = pe.permute(0, 2, 3, 1).reshape(pe.shape[0], -1)
    cfg = Siglip2VisionConfig.from_pretrained(SIGLIP2_ID)
    cfg.vision_use_head = False
    cfg.num_patches = num_patches
    vm = Siglip2VisionModel(cfg)
    vm.vision_model.load_state_dict(sd, strict=True)
    del src
    return vm


def load_siglip2(model_id: str = SIGLIP2_ID, device: str = "cuda", scratch: bool = False):
    processor = AutoImageProcessor.from_pretrained(SIGLIP2_ID)   # NaFlex processor for every variant
    cfg = Siglip2VisionConfig.from_pretrained(SIGLIP2_ID)
    cfg.vision_use_head = False          # read by Siglip2VisionTransformer; drops the MAP pooling head
    if scratch:
        vm = Siglip2VisionModel(cfg)
    elif model_id in FIXED_RES_IDS:
        vm = _fixed_res_into_naflex(model_id, FIXED_RES_IDS[model_id])
    else:
        vm = Siglip2VisionModel.from_pretrained(model_id, config=cfg, torch_dtype=torch.bfloat16)
    vm = vm.to(torch.bfloat16).to(device)
    assert getattr(vm.vision_model, "head", None) is None, "MAP head should be disabled"
    return processor, vm


def make_collate_siglip2(processor, max_num_patches: int, multilabel: bool = False):
    """Labels mirror the QVE collates: long class ids, or float32 vectors for multi-label (ChestMNIST)."""
    def collate(batch):
        imgs, ys, paths = zip(*batch)
        enc = processor(images=list(imgs), max_num_patches=max_num_patches, return_tensors="pt")
        aux = torch.cat([enc["spatial_shapes"].long(), enc["pixel_attention_mask"].long()], dim=1)
        y = (torch.tensor(np.array(ys), dtype=torch.float32) if multilabel
             else torch.tensor(ys, dtype=torch.long))
        return enc["pixel_values"], aux, y, paths
    return collate


def _masked_mean(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).to(tokens.dtype)
    return (tokens * m).sum(1) / m.sum(1).clamp(min=1.0)


def forward_siglip2(vision_backbone, pixel_values: torch.Tensor, aux: torch.Tensor,
                    requires_grad: bool = False) -> torch.Tensor:
    spatial_shapes, mask = aux[:, :2], aux[:, 2:]
    with torch.set_grad_enabled(requires_grad and torch.is_grad_enabled()):
        out = vision_backbone(pixel_values=pixel_values, pixel_attention_mask=mask,
                              spatial_shapes=spatial_shapes)
    return _masked_mean(out.last_hidden_state.float(), mask)


# =============================================================================
# DINOv2
# =============================================================================
PATCH = 14
_READOUT = {"mode": "mean"}


def set_readout(mode: str):
    assert mode in ("mean", "cls"), mode
    _READOUT["mode"] = mode


def load_dinov2(model_id: str = DINOV2_ID, device: str = "cuda", scratch: bool = False):
    processor = AutoImageProcessor.from_pretrained(DINOV2_ID)
    if scratch:
        vm = Dinov2Model(Dinov2Config.from_pretrained(model_id))
    else:
        vm = Dinov2Model.from_pretrained(model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    vm = vm.to(torch.bfloat16).to(device)
    assert getattr(vm.config, "num_register_tokens", 0) == 0, "expects DINOv2 without registers"
    return processor, vm


def make_collate_dinov2(processor, img_h: int, img_w: int, multilabel: bool = False):
    """Labels mirror the QVE collates: long class ids, or float32 vectors for multi-label (ChestMNIST).
    Dinov2Model has no padding mask, so all images of a batch share one fixed size; `aux` only carries
    the patch grid (for logging) so the training loops' `.to(device)` calls work unchanged."""
    assert img_h % PATCH == 0 and img_w % PATCH == 0, f"{img_h}x{img_w} must be multiples of {PATCH}"
    size = {"height": img_h, "width": img_w}

    def collate(batch):
        imgs, ys, paths = zip(*batch)
        enc = processor(images=list(imgs), size=size, do_resize=True, do_center_crop=False, return_tensors="pt")
        pix = enc["pixel_values"]
        assert pix.shape[-2:] == (img_h, img_w), pix.shape
        aux = torch.full((pix.shape[0], 2), 0, dtype=torch.long)
        aux[:, 0], aux[:, 1] = img_h // PATCH, img_w // PATCH
        y = (torch.tensor(np.array(ys), dtype=torch.float32) if multilabel
             else torch.tensor(ys, dtype=torch.long))
        return pix, aux, y, paths
    return collate


def forward_dinov2(vision_backbone, pixel_values: torch.Tensor, aux: torch.Tensor = None,
                   requires_grad: bool = False) -> torch.Tensor:
    with torch.set_grad_enabled(requires_grad and torch.is_grad_enabled()):
        out = vision_backbone(pixel_values=pixel_values)   # casts to the patch-embedding dtype itself
    tok = out.last_hidden_state.float()          # [B, 1 + N_patches, 1024], after the final LayerNorm
    return tok[:, 0] if _READOUT["mode"] == "cls" else tok[:, 1:].mean(1)


# =============================================================================
# Command-line glue used by the training scripts
# =============================================================================
_ACTIVE = {"forward": None}


def add_backbone_args(parser, max_num_patches: int, img_hw):
    """Backbone options; defaults are the per-dataset inputs used in the paper."""
    parser.add_argument("--backbone", choices=BACKBONES, required=True,
                        help="siglip2 (source-encoder control) or dinov2 (web-scale reference)")
    parser.add_argument("--model_id", type=str, default=None,
                        help=f"Hugging Face checkpoint (default: {SIGLIP2_ID} or {DINOV2_ID}); "
                             "google/siglip2-so400m-patch16-384 gives the fixed-resolution SigLIP2 check")
    parser.add_argument("--max_num_patches", type=int, default=max_num_patches,
                        help="SigLIP2 NaFlex patch budget, matched to QVE's pixel budget")
    parser.add_argument("--img_h", type=int, default=img_hw[0], help="DINOv2 input height (multiple of 14)")
    parser.add_argument("--img_w", type=int, default=img_hw[1], help="DINOv2 input width (multiple of 14)")
    parser.add_argument("--readout", choices=["mean", "cls"], default="mean",
                        help="DINOv2 readout: mean of patch tokens (main) or class token")


def finalize_backbone_args(parser, args):
    """Fill in the default checkpoint and reject options that only exist for QVE."""
    if args.model_id is None:
        args.model_id = SIGLIP2_ID if args.backbone == "siglip2" else DINOV2_ID
    for opt in ("use_multi_tap", "use_mil", "use_cross_attention"):
        if getattr(args, opt, False):
            parser.error(f"--{opt} is only implemented for QVE (it hooks Qwen3-VL encoder blocks)")


def setup_backbone(args, scratch: bool = False, device: str = "cuda"):
    """Returns (image processor, vision encoder) and selects the matching forward function."""
    if args.backbone == "siglip2":
        processor, vb = load_siglip2(args.model_id, device=device, scratch=scratch)
        _ACTIVE["forward"] = forward_siglip2
    else:
        set_readout(args.readout)
        processor, vb = load_dinov2(args.model_id, device=device, scratch=scratch)
        _ACTIVE["forward"] = forward_dinov2
    print(f"Loaded {args.backbone} ({'scratch' if scratch else 'pretrained'}) from {args.model_id}; "
          f"{input_description(args)}")
    return processor, vb


def make_collate(args, processor, multilabel: bool = False):
    if args.backbone == "siglip2":
        return make_collate_siglip2(processor, args.max_num_patches, multilabel=multilabel)
    return make_collate_dinov2(processor, args.img_h, args.img_w, multilabel=multilabel)


def forward_comparison(vision_backbone, pixel_values, aux, requires_grad: bool = False):
    """Same signature as the QVE scripts' forward_vision_positional; returns pooled features [B, D]."""
    return _ACTIVE["forward"](vision_backbone, pixel_values, aux, requires_grad=requires_grad)


def input_description(args) -> str:
    if args.backbone == "siglip2":
        return f"SigLIP2 NaFlex max_num_patches={args.max_num_patches}"
    return f"DINOv2 fixed {args.img_h}x{args.img_w} (h x w), readout={args.readout}"


def backbone_config(args) -> dict:
    if args.backbone == "siglip2":
        return {"backbone": "siglip2", "max_num_patches": args.max_num_patches}
    return {"backbone": "dinov2", "img_h": args.img_h, "img_w": args.img_w, "readout": args.readout}
