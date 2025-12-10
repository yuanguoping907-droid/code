import torch
import torch.nn as nn
from torchvision.models.resnet import ResNet, Bottleneck


# ---------------------------------------------------------
#   定义一个可输出 res2/res3/res4/res5 的 ResNet50 Backbone
# ---------------------------------------------------------
import torch
import torch.nn as nn
from torchvision.models.resnet import ResNet, Bottleneck


class ResNetBackbone(nn.Module):
    def __init__(self, pretrained=True,
                 out_features=("res2", "res3", "res4", "res5")):
        super().__init__()
        self.out_features = set(out_features)

        # ----- 建 ResNet50 -----
        backbone = ResNet(
            block=Bottleneck,
            layers=[3, 4, 6, 3],  # ResNet-50
            norm_layer=nn.BatchNorm2d,
        )

        if pretrained:
            state_dict = torch.hub.load_state_dict_from_url(
                "https://download.pytorch.org/models/resnet50-0676ba61.pth",
                progress=True
            )
            backbone.load_state_dict(state_dict)

        # ----- stem: conv1 + bn1 + relu + maxpool -----
        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        )

        # ----- 对应 Detectron2 的 res2~res5 -----
        self.res2 = backbone.layer1  # 输出通道 256, stride 4
        self.res3 = backbone.layer2  # 输出通道 512, stride 8
        self.res4 = backbone.layer3  # 输出通道 1024, stride 16
        self.res5 = backbone.layer4  # 输出通道 2048, stride 32

    def forward(self, x):
        outputs = {}

        # stem: stride 4 (conv1 stride2 + maxpool stride2)
        x = self.stem(x)        # C = 64, H/4, W/4

        # --------- res2 ---------
        x = self.res2(x)        # C = 256, H/4, W/4
        if "res2" in self.out_features:
            outputs["res2"] = x

        # --------- res3 ---------
        x = self.res3(x)        # C = 512, H/8, W/8
        if "res3" in self.out_features:
            outputs["res3"] = x

        # --------- res4 ---------
        x = self.res4(x)        # C = 1024, H/16, W/16
        if "res4" in self.out_features:
            outputs["res4"] = x

        # --------- res5 ---------
        x = self.res5(x)        # C = 2048, H/32, W/32
        if "res5" in self.out_features:
            outputs["res5"] = x

        return outputs


# ---------------------------------------------------------
# 测试代码（可直接运行）
# ---------------------------------------------------------
if __name__ == "__main__":
    model = ResNetBackbone(pretrained=True)

    inp = torch.randn(4, 3, 256, 256)
    feats = model(inp)

    for k, v in feats.items():
        print(k, v.shape)
