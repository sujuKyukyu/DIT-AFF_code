import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # 注册钩子函数
        self.forward_handle = self.target_layer.register_forward_hook(self.save_activation)
        self.backward_handle = self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):

        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        # 保存梯度
        if grad_output[0] is not None:
            self.gradients = grad_output[0].detach()

    def generate_cam(self, class_idx=None):
        if self.activations is None or self.gradients is None:
            raise ValueError("Activations or gradients are None. Make sure forward and backward passes have been executed.")

        # 获取激活值和梯度
        activations = self.activations  # [B, C, H, W]
        gradients = self.gradients  # [B, C, H, W]
        weights = torch.mean(gradients, dim=(2, 3), keepdim=False)
        weights = weights.unsqueeze(-1).unsqueeze(-1)

        cam = torch.sum(weights * activations, dim=1, keepdim=True)

        cam = F.relu(cam)

        B, C, H, W = cam.shape
        for b in range(B):
            cam_min = cam[b].min()
            cam_max = cam[b].max()
            if cam_max > cam_min:
                cam[b] = (cam[b] - cam_min) / (cam_max - cam_min)

        return cam

    def remove_hooks(self):
        """移除钩子函数"""
        if self.forward_handle is not None:
            self.forward_handle.remove()
        if self.backward_handle is not None:
            self.backward_handle.remove()
# ============================================================
# Feature Extractor
# ============================================================
class FeatureExtractor(nn.Module):
    def __init__(self, input_channels=3, output_channels=3, output_hw=(128, 128)):
        super(FeatureExtractor, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, stride=1, padding=1),  # Conv1
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),  # [B, 32, H/2, W/2]

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),  # Conv2
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),  # [B, 64, H/4, W/4]

            nn.Conv2d(64, output_channels, kernel_size=3, stride=1, padding=1),  # Conv3
            nn.BatchNorm2d(output_channels),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d(output_hw)  # 调整为 [B, output_channels, H, W]
        )

    def forward(self, x):
        return self.features(x)

# ============================================================
# Patient Level Image Aggregation
# ============================================================
class PatientImageAggregator(nn.Module):
    """多patch -> 患者级image representation"""
    def __init__(self, aggregation_method="mean"):
        super().__init__()
        self.method = aggregation_method

    def forward(self, image_features, patient_ids):
        unique_ids = torch.unique(patient_ids)
        patient_features = []
        for pid in unique_ids:
            mask = patient_ids == pid
            imgs = image_features[mask]
            if self.method == "mean":
                feat = torch.mean(imgs, dim=0)
            elif self.method == "max":
                feat = torch.max(imgs, dim=0)[0]
            elif self.method == "attention":
                weights = F.softmax(torch.mean(imgs, dim=[1, 2, 3]), dim=0)
                feat = torch.sum(imgs * weights[:, None, None, None], dim=0)
            else:
                raise ValueError("Unknown aggregation")
            patient_features.append(feat)
        return torch.stack(patient_features, dim=0)

# ============================================================
# Dual Modal Projection Head
# ============================================================
class CustomProjectionHead(nn.Module):
    """Image + Tabular projection for contrastive learning"""
    def __init__(self, image_input_dim, tab_input_dim, projection_dim=128):
        super().__init__()
        self.image_head = nn.Sequential(
            nn.Linear(image_input_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(1024, projection_dim),
            nn.BatchNorm1d(projection_dim)
        )
        self.tab_head = nn.Sequential(
            nn.Linear(tab_input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, projection_dim),
            nn.BatchNorm1d(projection_dim)
        )

    def forward(self, image_feature, tab_feature):
        img_proj = self.image_head(image_feature)
        tab_proj = self.tab_head(tab_feature)
        return img_proj, tab_proj

# ============================================================
# Gated Multimodal Layer
# ============================================================
class GatedMultimodalLayer(nn.Module):
    """ 带有动态残差连接的 Gated Multimodal Layer """
    def __init__(self, image_dim, table_dim, hidden_dim=1024):
        super(GatedMultimodalLayer, self).__init__()

        # 映射到高维空间
        self.image_fc = nn.Linear(image_dim, hidden_dim, bias=False)
        self.table_fc = nn.Linear(table_dim, hidden_dim, bias=False)

        # 门控信号生成
        self.gate_fc = nn.Linear(2 * hidden_dim, 1, bias=False)

        # 动态残差权重生成
        self.residual_weight_fc_image = nn.Linear(hidden_dim, 1, bias=False)
        self.residual_weight_fc_table = nn.Linear(hidden_dim, 1, bias=False)

        # 恢复到原始维度
        self.image_recover = nn.Linear(hidden_dim, image_dim, bias=False)
        self.table_recover = nn.Linear(hidden_dim, table_dim, bias=False)

        # 激活函数
        self.tanh = nn.Tanh()
        self.sigmoid = nn.Sigmoid()

    def forward(self, image_input, table_input):
        # 1. 映射到高维
        h_image = self.tanh(self.image_fc(image_input))
        h_table = self.tanh(self.table_fc(table_input))

        # 2. 生成门控信号
        combined = torch.cat((h_image, h_table), dim=-1)
        z = self.sigmoid(self.gate_fc(combined))

        # 3. 动态生成残差权重
        res_weight_image = self.sigmoid(self.residual_weight_fc_image(h_image))
        res_weight_table = self.sigmoid(self.residual_weight_fc_table(h_table))

        # 4. 使用门控信号动态调整，并引入动态残差连接
        image_prime = z * h_image + (1 - z) * h_table + res_weight_image * h_image
        table_prime = (1 - z) * h_image + z * h_table + res_weight_table * h_table

        # 5. 恢复到原始维度
        image_prime = self.image_recover(image_prime)
        table_prime = self.table_recover(table_prime)
        return image_prime, table_prime


# ============================================================
# Classifier
# ============================================================
class Classifier(nn.Module):
    def __init__(self, in_features, num_classes=2):
        super().__init__()
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.fc(self.dropout(x))

# ============================================================
# Main Model
# ============================================================
class DITAFF(nn.Module):
    def __init__(self, tab_dim=1, hw_size=(128, 128), channel_dim=3,
                 projection_dim=128, num_classes=2):
        super().__init__()
        # Feature extractor
        self.feature_extractor = FeatureExtractor(output_channels=channel_dim)
        # Patient aggregation
        self.aggregator = PatientImageAggregator(aggregation_method="mean")
        # Tabular embedding
        self.tab_embedding = nn.Sequential(
            nn.Linear(tab_dim, tab_dim),
            nn.ReLU(),
            nn.Linear(tab_dim, tab_dim)
        )
        # Spatial fusion
        self.gated = GatedMultimodalLayer(
            image_dim=hw_size[0] * hw_size[1],
            table_dim=tab_dim
        )
        self.norm_s = nn.LayerNorm(hw_size[0] * hw_size[1])
        self.tab_mlp_s = nn.Sequential(
            nn.Linear(hw_size[0] * hw_size[1] + tab_dim, hw_size[0] * hw_size[1] // 2),
            nn.ReLU(),
            nn.Linear(hw_size[0] * hw_size[1] // 2, hw_size[0] * hw_size[1])
        )
        # Channel fusion
        self.norm_c = nn.LayerNorm(channel_dim)
        self.tab_mlp_c = nn.Sequential(
            nn.Linear(channel_dim + tab_dim, channel_dim),
            nn.ReLU(),
            nn.Linear(channel_dim, channel_dim)
        )
        # Projection
        flat_dim = channel_dim * hw_size[0] * hw_size[1]
        self.projection_head = DualModalProjectionHead(flat_dim, tab_dim, projection_dim)
        # Classifier
        self.classifier = Classifier(projection_dim * 2, num_classes)

    def forward(self, patient_images, tab, patient_ids):
        # 1. Patient-level aggregation
        x = self.feature_extractor(patient_images)
        x = self.aggregator(x, patient_ids)
        B, C, H, W = x.shape

        # 2. Spatial fusion
        tab_emb = self.tab_embedding(tab)
        x_spatial = x.reshape(B, C, H * W)
        original_img = x_spatial.reshape(B, -1)  # unused but kept from original
        tab_spatial = tab_emb.unsqueeze(1).repeat(1, C, 1)
        x_spatial_prime, tab_spatial = self.gated(x_spatial, tab_spatial)
        x_s = self.norm_s(x_spatial_prime)
        x_s = torch.cat([x_s, tab_spatial], dim=-1)
        x_s = self.tab_mlp_s(x_s)
        x = x_spatial + x_s
        x = x.reshape(B, C, H, W)

        # 3. Channel fusion
        x_channel = x.permute(0, 2, 3, 1).reshape(B, H * W, C)
        x_norm = self.norm_c(x_channel)
        tab_channel = tab_emb.unsqueeze(1).repeat(1, H * W, 1)
        x_c = torch.cat([x_norm, tab_channel], dim=-1)
        x_c = self.tab_mlp_c(x_c)
        x_channel = x_channel + x_c
        x = x_channel.reshape(B, H, W, C).permute(0, 3, 1, 2)

        # 4. Dual projection
        image_flat = x.reshape(B, -1)
        img_proj, tab_proj = self.projection_head(image_flat, tab)

        # 5. Classification
        fused = torch.cat([img_proj, tab_proj], dim=-1)
        logits = self.classifier(fused)
        return logits, img_proj, tab_proj