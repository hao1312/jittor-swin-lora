import math
import jittor as jt
import jittor.nn as nn

from jimm import swin_large_patch4_window12_384_in22k

class LoRA_QKV_JT(nn.Module):
    def __init__(self, qkv, dim, r):
        super().__init__()
        self.qkv = qkv  # 原始QKV线性层
        self.dim = dim
        self.r = r
        # LoRA参数
        self.lora_a_q = nn.Linear(dim, r, bias=False)
        self.lora_b_q = nn.Linear(r, dim, bias=False)
        self.lora_a_k = nn.Linear(dim, r, bias=False)
        self.lora_b_k = nn.Linear(r, dim, bias=False)
        self.lora_a_v = nn.Linear(dim, r, bias=False)
        self.lora_b_v = nn.Linear(r, dim, bias=False)
        self.reset_parameters()

    def reset_parameters(self):
        for m in [self.lora_a_q, self.lora_a_k, self.lora_a_v]:
            nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
        for m in [self.lora_b_q, self.lora_b_k, self.lora_b_v]:
            nn.init.constant_(m.weight, 0.0)

    def execute(self, x):
        qkv = self.qkv(x)
        # x: [B, N, C]
        new_q = self.lora_b_q(self.lora_a_q(x))
        new_k = self.lora_b_k(self.lora_a_k(x))
        new_v = self.lora_b_v(self.lora_a_v(x))
        qkv[:, :, :self.dim] += new_q
        qkv[:, :, self.dim:2*self.dim] += new_k
        qkv[:, :, 2*self.dim:] += new_v
        return qkv

class LoRA_Swin_JT(nn.Module):
    def __init__(self, swin_model, r=4, lora_layers=None):
        super().__init__()
        self.swin = swin_model
        self.r = r
        # 遍历所有stage和block
        for stage_idx, stage in enumerate(self.swin.layers):
            for block_idx, block in enumerate(stage.blocks):
                # 可选：只对部分层加LoRA
                if lora_layers is not None and (stage_idx, block_idx) not in lora_layers:
                    continue
                qkv = block.attn.qkv
                dim = qkv.in_features
                block.attn.qkv = LoRA_QKV_JT(qkv, dim, r)

    def execute(self, x):
        return self.swin(x)


def freeze_swinvit_for_lora(model, unfreeze_last_n_stages=1, log_file="./param_freeze_log.txt"):
    """
    model: LoRA_Swin_JT 或 SwinTransformer模型
    unfreeze_last_n_stages: 解冻最后N个stage（BasicLayer）
    log_file: 记录参数冻结情况的文件名
    """
    # 兼容 LoRA_Swin_JT 和 SwinTransformer
    if hasattr(model, "swin"):
        swin_model = model.swin
    else:
        swin_model = model
    total_stages = len(swin_model.layers)
    log_lines = []
    for name, param in model.named_parameters():
        param_shape = tuple(param.shape)
        param_numel = int(jt.prod(jt.array(param_shape)))
        # 1. patch_embed（输入层）不冻结
        if 'patch_embed' in name:
            param.start_grad()
            status = "未冻结"
        # 2. 下采样层不冻结
        elif 'downsample' in name:
            param.start_grad()
            status = "未冻结"
        # 3. head不冻结
        elif 'head' in name:
            param.start_grad()
            status = "未冻结"
        # 4. LayerNorm不冻结
        elif 'norm' in name.lower():
            param.start_grad()
            status = "未冻结"
        # 5. LoRA层不冻结
        elif 'lora' in name:
            param.start_grad()
            status = "未冻结"
        # 6. 最后N个stage不冻结
        elif any([f'layers.{i}' in name for i in range(total_stages-unfreeze_last_n_stages, total_stages)]):
            param.start_grad()
            status = "未冻结"
        # 7. 其余全部冻结
        else:
            param.stop_grad()
            status = "已冻结"
        log_lines.append(f"{status}\t{name}\tshape={param_shape}\tcount={param_numel}")
    # 写入到txt文件
    with open(log_file, "w") as f:
        for line in log_lines:
            f.write(line + "\n")
    print(f"参数冻结情况已写入 {log_file}")

if __name__ == "__main__":
    # 测试构建和执行
    # model = vit_base_patch16_224(pretrained=True, num_classes=6)
    # # 2. 加载预训练权重
    # lora_vit = LoRA_ViT_JT(model, r=4)
    # print(lora_vit)
    swin_model = swin_large_patch4_window12_384_in22k(pretrained=True, num_classes=6)
    lora_swin = LoRA_Swin_JT(swin_model, r=4)
    freeze_swinvit_for_lora(lora_swin, unfreeze_last_n_stages=1)
    
