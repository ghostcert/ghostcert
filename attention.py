import torch
import numpy as np



def extract_attention(model, feature_extractor, x):
    with torch.no_grad():
        out = feature_extractor(x)
    att_mat = list(out.values())
    att_mat = torch.stack(att_mat).squeeze().cuda()
    # Average the attention weights across all heads. 
    # att_mat = torch.mean(att_mat, dim=1)
    return att_mat

def create_attn_mask(att_mat):
    # To account for residual connections, we add an identity matrix to the
    # attention matrix and re-normalize the weights.
    residual_att = torch.eye(att_mat.size(1)).cuda()
    aug_att_mat = att_mat + residual_att
    aug_att_mat = aug_att_mat / aug_att_mat.sum(dim=-1).unsqueeze(-1)

    # Recursively multiply the weight matrices
    joint_attentions = torch.zeros(aug_att_mat.size()).cuda()
    joint_attentions[0] = aug_att_mat[0]

    for n in range(1, aug_att_mat.size(0)):
        joint_attentions[n] = torch.matmul(aug_att_mat[n], joint_attentions[n-1])
        
    # Attention from the output token to the input space.
    v = joint_attentions[-1]
    grid_size = int(np.sqrt(aug_att_mat.size(-1)))
    mask = v[0, 1:].reshape(grid_size, grid_size).detach().cpu().numpy()

    # For viz only
    # mask = cv2.resize(mask / mask.max(), (256, 256)) 
    # return mask
    mask = torch.nn.functional.interpolate(torch.tensor(mask).unsqueeze(0).unsqueeze(0), size=(224, 224), mode='bicubic')
    return mask.detach().cpu().numpy()

def rollout(att_mat, discard_ratio, head_fusion):
    result = torch.eye(att_mat[0].size(-1)).cuda()
    with torch.no_grad():
        for attention in att_mat:
            attention = attention.unsqueeze(0)
            if head_fusion == "mean":
                attention_heads_fused = attention.mean(axis=1)
            elif head_fusion == "max":
                attention_heads_fused = attention.max(axis=1)[0]
            elif head_fusion == "min":
                attention_heads_fused = attention.min(axis=1)[0]
            else:
                raise "Attention head fusion type Not supported"

            # Drop the lowest att_mat, but
            # don't drop the class token
            original_shape = attention_heads_fused.size()
            flat = attention_heads_fused.view(attention_heads_fused.size(0), -1)
            _, indices = flat.topk(int(flat.size(-1)*discard_ratio), -1, False)
            indices = indices[indices != 0]
            flat[0, indices] = 0
            attention_heads_fused = attention_heads_fused * flat.view(original_shape)
            I = torch.eye(attention_heads_fused.size(-1)).cuda()
            a = (attention_heads_fused + 1.0*I)/2
            a = a / a.sum(dim=-1)
            result = torch.matmul(a, result)
    
    # Look at the total attention between the class token,
    # and the image patches
    mask = result[0, 0 , 1 :]
    # In case of 224x224 image, this brings us from 196 to 14
    width = int(mask.size(-1)**0.5)
    mask = mask.reshape(width, width).cpu().numpy()
    mask = mask / np.max(mask)
    # For viz only
    # mask = cv2.resize(mask / mask.max(), (224, 224)) 
    # return mask
    mask = torch.nn.functional.interpolate(torch.tensor(mask).unsqueeze(0).unsqueeze(0), size=(224, 224), mode='bicubic')
    return mask.detach().cpu().numpy()
