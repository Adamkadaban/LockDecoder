"""Reader: U-Net over a pretrained ConvNeXt encoder predicting the amodal blade outline mask."""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Sequential):
    def __init__(self, cin, cout, k=3):
        super().__init__(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False), nn.BatchNorm2d(cout), nn.GELU())


class Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(ConvBNAct(cin + cskip, cout), ConvBNAct(cout, cout))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], 1))


class UNet(nn.Module):
    def __init__(self, encoder="convnext_tiny.fb_in22k", out_ch=1, pretrained=True, width=1.0):
        super().__init__()
        self.enc = timm.create_model(encoder, features_only=True, pretrained=pretrained)
        chs = self.enc.feature_info.channels()  # strides 4, 8, 16, 32
        # Decoder channels scale with `width`; the stride-1 and stride-2 layers cost as much as a
        # ConvNeXt-Tiny encoder on a 768 x 320 crop, so a fast student narrows them.
        c = lambda n: max(8, int(round(n * width / 8)) * 8)  # noqa: E731
        self.stem = nn.Sequential(ConvBNAct(3, c(24)), ConvBNAct(c(24), c(24)))           # stride 1
        self.stem2 = nn.Sequential(nn.Conv2d(c(24), c(48), 3, 2, 1, bias=False), nn.BatchNorm2d(c(48)), nn.GELU(),
                                   ConvBNAct(c(48), c(48)))                            # stride 2
        self.up3 = Up(chs[3], chs[2], c(256))
        self.up2 = Up(c(256), chs[1], c(128))
        self.up1 = Up(c(128), chs[0], c(96))
        self.up0 = Up(c(96), c(48), c(64))
        self.upf = Up(c(64), c(24), c(32))
        self.head = nn.Conv2d(c(32), out_ch, 1)

    def forward(self, x):
        s1 = self.stem(x)
        s2 = self.stem2(s1)
        f = self.enc(x)
        y = self.up3(f[3], f[2])
        y = self.up2(y, f[1])
        y = self.up1(y, f[0])
        y = self.up0(y, s2)
        y = self.upf(y, s1)
        return self.head(y)


class Locator(nn.Module):
    """Heatmap landmark model at stride 4."""

    def __init__(self, encoder="convnext_tiny.fb_in22k", k=4, pretrained=True, width=1.0):
        super().__init__()
        self.enc = timm.create_model(encoder, features_only=True, pretrained=pretrained)
        chs = self.enc.feature_info.channels()
        c3, c2, c1 = (max(8, int(round(c * width))) for c in (256, 128, 96))
        self.up3 = Up(chs[3], chs[2], c3)
        self.up2 = Up(c3, chs[1], c2)
        self.up1 = Up(c2, chs[0], c1)
        self.head = nn.Conv2d(c1, k, 1)

    def forward(self, x):
        f = self.enc(x)
        y = self.up3(f[3], f[2])
        y = self.up2(y, f[1])
        y = self.up1(y, f[0])
        return self.head(y)


def load_locator(path, device="cpu"):
    """A locator checkpoint and its model; a config.json beside it names the encoder and decoder width
    (students). Without one it is a ConvNeXt-Tiny locator (Atto if the path says so)."""
    import json
    from pathlib import Path
    sd = torch.load(path, map_location=device)
    cfg_path = Path(path).with_name("config.json")
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    encoder = cfg.get("encoder") or ("convnext_atto.d2_in1k" if "atto" in str(path) else "convnext_tiny.fb_in22k")
    model = Locator(encoder=encoder, pretrained=False, width=cfg.get("width", 1.0))
    model.load_state_dict(sd)
    return model


def load_reader(path, device="cpu"):
    """A reader checkpoint and its UNet. A config.json beside the checkpoint names the encoder and
    decoder width (students); without one it is a ConvNeXt-Tiny reader (Atto if the path says so)."""
    import json
    from pathlib import Path
    sd = torch.load(path, map_location=device)
    cfg_path = Path(path).with_name("config.json")
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    encoder = cfg.get("encoder") or ("convnext_atto.d2_in1k" if "atto" in str(path) else "convnext_tiny.fb_in22k")
    model = UNet(encoder=encoder, out_ch=sd["head.weight"].shape[0], pretrained=False, width=cfg.get("width", 1.0))
    model.load_state_dict(sd)
    return model
