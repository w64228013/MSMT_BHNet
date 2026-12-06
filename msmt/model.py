"""Executable P2 / CA / target-prior model; no edits to site-packages."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.modules import C3k2, Conv, Detect, Segment
from ultralytics.nn.tasks import SegmentationModel


class CoordinateAttention(nn.Module):
    def __init__(self, channels, reduction=32):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.reduce = nn.Sequential(nn.Conv2d(channels, hidden, 1, bias=False),
                                    nn.BatchNorm2d(hidden), nn.Hardswish())
        self.height = nn.Conv2d(hidden, channels, 1)
        self.width = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        h, w = x.shape[-2:]
        v = torch.cat((x.mean(3, keepdim=True), x.mean(2, keepdim=True).transpose(2, 3)), 2)
        vh, vw = self.reduce(v).split((h, w), 2)
        return x * self.height(vh).sigmoid() * self.width(vw.transpose(2, 3)).sigmoid()


class P2Neck(nn.Module):
    """Concatenation + actual Ultralytics C3k2, with P2--P5 output strides."""
    def __init__(self, ch):
        super().__init__()
        c2, c3, c4, c5 = ch
        self.ca2, self.ca3 = CoordinateAttention(c2), CoordinateAttention(c3)
        self.lateral = nn.ModuleList(Conv(c, c, 1) for c in ch)
        self.top4 = C3k2(c4 + c5, c4, n=1, c3k=False)
        self.top3 = C3k2(c3 + c4, c3, n=1, c3k=False)
        self.top2 = C3k2(c2 + c3, c2, n=1, c3k=False)
        self.down = nn.ModuleList([Conv(c2, c3, 3, 2), Conv(c3, c4, 3, 2), Conv(c4, c5, 3, 2)])
        self.bottom = nn.ModuleList([C3k2(2*c3, c3, n=1), C3k2(2*c4, c4, n=1),
                                     C3k2(2*c5, c5, n=1, c3k=True)])

    @staticmethod
    def join(shallow, deep):
        return torch.cat((shallow, F.interpolate(deep, size=shallow.shape[-2:], mode="nearest")), 1)

    def forward(self, xs):
        p2, p3, p4, p5 = xs
        p2, p3 = self.ca2(p2), self.ca3(p3)
        p2, p3, p4, p5 = [m(x) for m, x in zip(self.lateral, (p2, p3, p4, p5))]
        n4 = self.top4(self.join(p4, p5))
        n3 = self.top3(self.join(p3, n4))
        n2 = self.top2(self.join(p2, n3))
        b3 = self.bottom[0](torch.cat((self.down[0](n2), n3), 1))
        b4 = self.bottom[1](torch.cat((self.down[1](b3), n4), 1))
        b5 = self.bottom[2](torch.cat((self.down[2](b4), p5), 1))
        return [n2, b3, b4, b5]


class TargetHead(nn.Module):
    def __init__(self, ch):
        super().__init__()
        hidden = max(32, ch[0] // 2)
        self.projections = nn.ModuleList(Conv(c, hidden, 1) for c in ch)
        self.output = nn.Sequential(Conv(hidden*3, hidden, 3), Conv(hidden, hidden//2, 3),
                                    nn.Conv2d(hidden//2, 1, 1))

    def forward(self, xs):
        size = xs[0].shape[-2:]
        xs = [F.interpolate(m(x), size=size, mode="bilinear", align_corners=False)
              for m, x in zip(self.projections, xs)]
        return self.output(torch.cat(xs, 1))


class AuxiliaryTargetHead(Segment):
    """Native YOLO11 hole predictions plus an ungated, supervised Target branch."""
    def __init__(self, original, ch, settings=None):
        self.legacy = original.legacy
        super().__init__(nc=original.nc, nm=original.nm, npr=original.npr, ch=tuple(ch))
        self.load_state_dict(original.state_dict(), strict=True)
        self.stride = original.stride.clone()
        self.i, self.f, self.type = original.i, original.f, "AuxiliaryTargetHead"
        self.settings = deepcopy(settings or {})
        self.target_head = TargetHead(ch)
        self.np = sum(p.numel() for p in self.parameters())

    def forward(self, x):
        if self.export:
            raise NotImplementedError("Use PyTorch .pt inference for the auxiliary Target output.")
        if self.settings.get("freeze_target", False):
            self.target_head.eval()
        # Segment.forward mutates its feature list, so compute the auxiliary map first.
        target = self.target_head(x)
        holes = super().forward(x)
        # There is deliberately no target-to-hole gating in this comparison model.
        return (*holes, target)


class MSMTHead(Segment):
    """Standard YOLO boxes/mask coefficients plus a separately supervised target map."""
    def __init__(self, ch, nc=1, settings=None):
        self.legacy = False  # use YOLO11's depthwise classification branch
        super().__init__(nc=nc, nm=32, npr=128, ch=tuple(ch))
        self.settings = deepcopy(settings or {})
        self.neck = P2Neck(ch)
        self.target_head = TargetHead(ch[1:])
        self.alpha_logit = nn.Parameter(torch.tensor(float(self.settings.get("alpha_logit_init", 0.0))))
        self.log_variances = nn.Parameter(torch.zeros(3))
        self.proto_fuse = Conv(ch[0] + ch[1], ch[0], 1)
        # Keep prototypes at stride 4. Fuse N2 and resized B3 before projection.
        self.proto = nn.Sequential(Conv(ch[0], 128, 3), Conv(128, 128, 3), nn.Conv2d(128, 32, 1))
        self.stride = torch.tensor([4., 8., 16., 32.])
        self.bias_init()

    def forward(self, x):
        levels = self.neck(x)
        if self.settings.get("freeze_target", False):
            self.target_head.eval()  # freeze running BN statistics as well as weights
        target = self.target_head(levels[1:])
        prior = target.sigmoid()
        if self.settings.get("detach_target", False):
            prior = prior.detach()
        alpha = self.alpha_logit.sigmoid()
        conditioned = [f * (1 + alpha * F.interpolate(prior, size=f.shape[-2:], mode="bilinear",
                                                     align_corners=False)) for f in levels]
        p = self.proto(self.proto_fuse(torch.cat((conditioned[0], F.interpolate(
            conditioned[1], size=conditioned[0].shape[-2:], mode="bilinear", align_corners=False)), 1)))
        bs = p.shape[0]
        mc = torch.cat([self.cv4[i](f).view(bs, self.nm, -1) for i, f in enumerate(conditioned)], 2)
        detection = Detect.forward(self, conditioned)
        if self.training:
            return detection, mc, p, target
        if self.export:
            raise NotImplementedError("Use PyTorch .pt inference; export is not implemented for the auxiliary output.")
        # Existing Ultralytics segmentation predictors read positions 0 and 1.
        return torch.cat((detection[0], mc), 1), (detection[1], mc, p), target


class MSMTModel(SegmentationModel):
    def __init__(self, scale="s", settings=None, verbose=False):
        if scale not in ("n", "s"):
            raise ValueError("Supported scales are n (smoke checks) and s (manuscript configuration).")
        super().__init__(f"yolo11{scale}-seg.yaml", ch=3, nc=1, verbose=verbose)
        backbone = list(self.model.children())[:11]
        channels = [backbone[i].cv2.conv.out_channels for i in (2, 4, 6, 10)]
        head = MSMTHead(channels, settings=settings)
        head.i, head.f, head.type = 11, [2, 4, 6, 10], "MSMTHead"
        head.np = sum(p.numel() for p in head.parameters())
        self.model = nn.Sequential(*backbone, head)
        self.save = [2, 4, 6, 10]
        self.stride = head.stride
        self.names = {0: "bullet_hole"}
        self.yaml["msmt_settings"] = deepcopy(settings or {})
        self.yaml["msmt_scale"] = scale
        self.yaml["model_kind"] = "msmt"
        self.task = "segment"

    def init_criterion(self):
        from .loss import MixedSupervisionLoss
        return MixedSupervisionLoss(self, method=True)


class BaselineModel(SegmentationModel):
    """YOLO11-Seg with mixed-label eligibility and an auxiliary Target head."""
    def __init__(self, scale="s", settings=None, verbose=False):
        if scale not in ("n", "s"):
            raise ValueError("Supported scales are n and s.")
        super().__init__(f"yolo11{scale}-seg.yaml", ch=3, nc=1, verbose=verbose)
        original = self.model[-1]
        channels = [branch[0].conv.in_channels for branch in original.cv2]
        self.model[-1] = AuxiliaryTargetHead(original, channels, settings)
        self.yaml["msmt_settings"] = deepcopy(settings or {})
        self.yaml["msmt_scale"] = scale
        self.yaml["model_kind"] = "baseline"
        self.yaml["auxiliary_target"] = True
        self.names = {0: "bullet_hole"}
        self.task = "segment"

    def init_criterion(self):
        from .loss import MixedSupervisionLoss
        return MixedSupervisionLoss(self, method=False)
