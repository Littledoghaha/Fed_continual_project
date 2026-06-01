"""
模型定义模块。

定义了带分解参数结构的 SimpleCNN。

模型结构：
Conv(3->32) + ReLU + MaxPool
Conv(32->64) + ReLU + MaxPool
Conv(64->128) + ReLU + AdaptiveAvgPool
Flatten
FC(128*4*4 -> 256) + ReLU + Dropout
FC(256 -> num_classes)

分解参数形式：
theta = shared_weight * sigmoid(mask) + adaptive_weight
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class DecomposedDense(nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        use_bias=False,
        lambda_l1=None,
        lambda_mask=None,
        shared=None,
        adaptive=None,
        from_kb=None,
        atten=None,
        mask=None,
        bias=None,
        args=None,
        **kwargs,
    ):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.args = args
        self.use_bias = use_bias

        self.lambda_l1 = lambda_l1
        self.lambda_mask = lambda_mask

        # 默认不在 eval 阶段剪枝，除非 config 里显式设置 enable_pruning=true
        self.enable_pruning = (
            bool(getattr(args, "enable_pruning", False))
            if args is not None
            else False
        )

        self.sw = (
            nn.Parameter(shared.clone().detach(), requires_grad=True)
            if shared is not None
            else None
        )

        self.aw = (
            nn.Parameter(adaptive.clone().detach(), requires_grad=True)
            if adaptive is not None
            else None
        )

        # 注意：
        # 这里的 mask 是 raw mask/logits。
        # forward 里会执行 sigmoid(mask)，保证 mask 在 0~1。
        self.mask = (
            nn.Parameter(mask.clone().detach(), requires_grad=True)
            if mask is not None
            else None
        )

        self.bias = (
            nn.Parameter(bias.clone().detach(), requires_grad=True)
            if bias is not None
            else None
        )

        if from_kb is not None:
            self.aw_kb = nn.Parameter(from_kb.clone().detach(), requires_grad=False)
        else:
            self.aw_kb = None

        self.atten = (
            nn.Parameter(atten.clone().detach(), requires_grad=True)
            if atten is not None
            else None
        )

    def l1_pruning(self, weights, hyp):
        """
        简单硬阈值剪枝：
        abs(weight) <= hyp 的权重置 0。
        """
        if hyp is None:
            return weights

        hard_threshold = torch.gt(torch.abs(weights), hyp).float()
        return weights * hard_threshold

    def forward(self, inputs):
        if self.sw is None or self.aw is None or self.mask is None:
            raise RuntimeError("DecomposedDense 参数未正确初始化。")

        # adaptive 权重
        aw = self.aw

        # mask 每次 forward 都经过 sigmoid，避免 mask 训练后变成负数或过大
        mask = torch.sigmoid(self.mask)

        # 默认不剪枝。
        # 只有 enable_pruning=True 且 eval 模式时，才执行剪枝。
        if (not self.training) and self.enable_pruning:
            aw = self.l1_pruning(aw, self.lambda_l1)
            mask = self.l1_pruning(mask, self.lambda_mask)

        # 分解参数组合
        theta = self.sw * mask + aw

        # 如果存在知识库参数，则叠加知识库部分
        if self.aw_kb is not None and self.atten is not None:
            # aw_kb: [K, out_features, in_features]
            # atten: [K]
            kb_part = torch.sum(
                self.aw_kb * self.atten.view(-1, 1, 1),
                dim=0
            )
            theta = theta + kb_part

        return F.linear(inputs, theta, self.bias)


class DecomposedConv(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        activation=None,
        use_bias=False,
        lambda_l1=None,
        lambda_mask=None,
        shared=None,
        adaptive=None,
        from_kb=None,
        atten=None,
        mask=None,
        bias=None,
        args=None,
        **kwargs,
    ):
        super().__init__()

        self.args = args
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.kernel_size = (
            kernel_size
            if isinstance(kernel_size, tuple)
            else (kernel_size, kernel_size)
        )

        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.activation = activation
        self.use_bias = use_bias

        self.lambda_l1 = lambda_l1
        self.lambda_mask = lambda_mask

        # 默认不在 eval 阶段剪枝，除非 config 里显式设置 enable_pruning=true
        self.enable_pruning = (
            bool(getattr(args, "enable_pruning", False))
            if args is not None
            else False
        )

        self.sw = (
            nn.Parameter(shared.clone().detach(), requires_grad=True)
            if shared is not None
            else None
        )

        self.aw = (
            nn.Parameter(adaptive.clone().detach(), requires_grad=True)
            if adaptive is not None
            else None
        )

        # 注意：
        # 这里的 mask 是 raw mask/logits。
        # forward 里会执行 sigmoid(mask)，保证 mask 在 0~1。
        self.mask = (
            nn.Parameter(mask.clone().detach(), requires_grad=True)
            if mask is not None
            else None
        )

        self.bias = (
            nn.Parameter(bias.clone().detach(), requires_grad=True)
            if bias is not None
            else None
        )

        if from_kb is not None:
            self.aw_kb = nn.Parameter(from_kb.clone().detach(), requires_grad=False)
        else:
            self.aw_kb = None

        self.atten = (
            nn.Parameter(atten.clone().detach(), requires_grad=True)
            if atten is not None
            else None
        )

    def l1_pruning(self, weights, hyp):
        """
        简单硬阈值剪枝：
        abs(weight) <= hyp 的权重置 0。
        """
        if hyp is None:
            return weights

        hard_threshold = torch.gt(torch.abs(weights), hyp).float()
        return weights * hard_threshold

    def forward(self, inputs):
        if self.sw is None or self.aw is None or self.mask is None:
            raise RuntimeError("DecomposedConv 参数未正确初始化。")

        # adaptive 权重
        aw = self.aw

        # mask 每次 forward 都经过 sigmoid，避免 mask 训练后变成负数或过大
        mask = torch.sigmoid(self.mask)

        # 默认不剪枝。
        # 只有 enable_pruning=True 且 eval 模式时，才执行剪枝。
        if (not self.training) and self.enable_pruning:
            aw = self.l1_pruning(aw, self.lambda_l1)
            mask = self.l1_pruning(mask, self.lambda_mask)

        # 分解参数组合
        theta = self.sw * mask + aw

        # 如果存在知识库参数，则叠加知识库部分
        if self.aw_kb is not None and self.atten is not None:
            # aw_kb: [K, out_channels, in_channels, k, k]
            # atten: [K]
            kb_part = torch.sum(
                self.aw_kb * self.atten.view(-1, 1, 1, 1, 1),
                dim=0
            )
            theta = theta + kb_part

        return F.conv2d(
            inputs,
            theta,
            bias=self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )


class SimpleCNN(nn.Module):
    """
    带分解参数结构的 SimpleCNN。

    输入:
        CIFAR-10: [B, 3, 32, 32]
        FashionMNIST 如果转成 3 通道，也可以用 [B, 3, 32, 32]

    输出:
        [B, num_classes]
    """

    def __init__(self, args=None, num_classes=10, in_channels=3):
        super().__init__()

        if args is None:
            from types import SimpleNamespace

            args = SimpleNamespace(
                lambda_l1=1e-4,
                lambda_mask=1e-4,
                enable_pruning=False,
                device="cuda" if torch.cuda.is_available() else "cpu",
            )

        self.args = args
        self.num_classes = num_classes
        self.in_channels = in_channels

        self.device = torch.device(
            args.device if torch.cuda.is_available() else "cpu"
        )

        self.initializer = nn.init.xavier_uniform_
        self.adaptive_factor = 3

        # 每一层的形状
        # 卷积层: (in_channels, out_channels, kernel_size)
        # 全连接层: (in_features, out_features)
        self.shapes = [
            (in_channels, 32, 3),      # conv1
            (32, 64, 3),              # conv2
            (64, 128, 3),             # conv3
            (128 * 4 * 4, 256),       # fc1
        ]

        self.decomposed_variables = {
            "shared": [],
            "adaptive": {},
            "mask": {},
            "bias": {},
            "atten": {},
            "from_kb": {},
        }

        # 当前版本默认单任务 id 为 0
        self.task_id = 0

        # 初始化分解参数
        initial_weights = self.init_global_weights()
        self.init_decomposed_variables(initial_weights)

        # ===== 特征提取部分 =====
        self.conv1 = self.conv_decomposed(
            lid=0,
            tid=self.task_id,
            stride=1,
            padding=1,
        )
        self.relu1 = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(kernel_size=2)

        self.conv2 = self.conv_decomposed(
            lid=1,
            tid=self.task_id,
            stride=1,
            padding=1,
        )
        self.relu2 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool2d(kernel_size=2)

        self.conv3 = self.conv_decomposed(
            lid=2,
            tid=self.task_id,
            stride=1,
            padding=1,
        )
        self.relu3 = nn.ReLU(inplace=True)
        self.gap = nn.AdaptiveAvgPool2d((4, 4))

        # ===== 分类部分 =====
        self.flatten = nn.Flatten()

        self.fc1 = self.dense_decomposed(
            lid=3,
            tid=self.task_id,
        )
        self.relu_fc1 = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=0.2)

        # 最后一层普通 Linear
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        # feature extractor
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)

        x = self.conv3(x)
        x = self.relu3(x)
        x = self.gap(x)

        # classifier
        x = self.flatten(x)

        x = self.fc1(x)
        x = self.relu_fc1(x)
        x = self.dropout(x)

        x = self.fc2(x)

        return x

    # =========================
    # 初始化逻辑
    # =========================

    def init_global_weights(self):
        """
        初始化 shared weights。
        """
        global_weights = []

        for shape in self.shapes:
            if len(shape) == 3:
                # conv: [out_channels, in_channels, k, k]
                tensor = torch.empty(shape[1], shape[0], shape[2], shape[2])
            else:
                # dense: [out_features, in_features]
                tensor = torch.empty(shape[1], shape[0])

            self.initializer(tensor)
            global_weights.append(tensor.detach().cpu().numpy())

        return global_weights

    def init_decomposed_variables(self, initial_weights):
        """
        初始化 shared/adaptive/mask/bias/from_kb/atten。
        """
        self.decomposed_variables["shared"] = [
            nn.Parameter(
                torch.tensor(initial_weights[i], dtype=torch.float32),
                requires_grad=True,
            )
            for i in range(len(self.shapes))
        ]

        tid = self.task_id

        for lid in range(len(self.shapes)):
            for var_type in ["adaptive", "bias", "mask", "atten", "from_kb"]:
                self.create_variable(var_type, lid, tid)

    def create_variable(self, var_type, lid, tid=0):
        """
        创建指定类型的分解变量。
        """
        trainable = True

        if tid not in self.decomposed_variables[var_type]:
            self.decomposed_variables[var_type][tid] = {}

        if var_type == "adaptive":
            # adaptive 初始化为 shared / adaptive_factor
            init_value = (
                self.decomposed_variables["shared"][lid]
                .detach()
                .cpu()
                .numpy()
                / self.adaptive_factor
            )

        elif var_type == "from_kb":
            # 当前单任务版本暂不使用知识库，初始化为 0
            if len(self.shapes[lid]) == 3:
                shape = (
                    1,
                    self.shapes[lid][1],
                    self.shapes[lid][0],
                    self.shapes[lid][2],
                    self.shapes[lid][2],
                )
            else:
                shape = (
                    1,
                    self.shapes[lid][1],
                    self.shapes[lid][0],
                )

            init_value = np.zeros(shape, dtype=np.float32)
            trainable = False

        elif var_type == "bias":
            # bias 不建议使用 randn 初始化，容易造成初期激活偏移
            init_value = np.zeros(
                (self.shapes[lid][1],),
                dtype=np.float32,
            )

        elif var_type == "mask":
            # mask 使用 logits 形式。
            # forward 中会执行 sigmoid(mask)。
            # 初始化为 0，则 sigmoid(0)=0.5。
            if len(self.shapes[lid]) == 3:
                shape = (
                    self.shapes[lid][1],
                    self.shapes[lid][0],
                    self.shapes[lid][2],
                    self.shapes[lid][2],
                )
            else:
                shape = (
                    self.shapes[lid][1],
                    self.shapes[lid][0],
                )

            init_value = np.zeros(shape, dtype=np.float32)

        elif var_type == "atten":
            # 对 from_kb 的每个知识块给一个权重。
            # 当前只有 1 个占位知识块。
            init_value = np.ones((1,), dtype=np.float32)

        else:
            raise ValueError(f"Unknown var_type: {var_type}")

        var = torch.tensor(
            init_value,
            requires_grad=trainable,
            dtype=torch.float32,
        )

        self.decomposed_variables[var_type][tid][lid] = var

    def get_variable(self, var_type, lid, tid=0):
        if var_type == "shared":
            return self.decomposed_variables[var_type][lid]

        return self.decomposed_variables[var_type][tid][lid]

    def generate_mask(self, mask):
        """
        保留这个函数是为了兼容旧代码。
        但当前版本不再在构造层时调用它。
        mask 的 sigmoid 会在 DecomposedConv / DecomposedDense 的 forward 中执行。
        """
        if not isinstance(mask, torch.Tensor):
            mask = torch.tensor(mask, dtype=torch.float32)

        return torch.sigmoid(mask)

    def conv_decomposed(self, lid, tid, stride=1, padding=0):
        return DecomposedConv(
            in_channels=self.shapes[lid][0],
            out_channels=self.shapes[lid][1],
            kernel_size=self.shapes[lid][2],
            stride=stride,
            padding=padding,
            lambda_l1=self.args.lambda_l1,
            lambda_mask=self.args.lambda_mask,
            shared=self.get_variable("shared", lid),
            adaptive=self.get_variable("adaptive", lid, tid),
            from_kb=self.get_variable("from_kb", lid, tid),
            atten=self.get_variable("atten", lid, tid),
            bias=self.get_variable("bias", lid, tid),
            use_bias=True,

            # 这里传 raw mask，不提前 sigmoid
            mask=self.get_variable("mask", lid, tid),

            args=self.args,
        )

    def dense_decomposed(self, lid, tid):
        return DecomposedDense(
            in_features=self.shapes[lid][0],
            out_features=self.shapes[lid][1],
            lambda_l1=self.args.lambda_l1,
            lambda_mask=self.args.lambda_mask,
            shared=self.get_variable("shared", lid),
            adaptive=self.get_variable("adaptive", lid, tid),
            from_kb=self.get_variable("from_kb", lid, tid),
            atten=self.get_variable("atten", lid, tid),
            bias=self.get_variable("bias", lid, tid),
            use_bias=True,

            # 这里传 raw mask，不提前 sigmoid
            mask=self.get_variable("mask", lid, tid),

            args=self.args,
        )