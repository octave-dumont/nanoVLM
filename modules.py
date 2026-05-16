import torch
import torch.nn as nn
from typing import Union

class PatchEmbedding(nn.Module):
    def __init__(self, n_channels: int, token_dim: int, patch_size: int):
        super().__init__()
        self.patch_embed = nn.Conv2d(n_channels, token_dim, 
                                     kernel_size=patch_size, 
                                     stride=patch_size)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        x = x.flatten(2)
        x = x.transpose(1, 2)
        return x
    
class TransformerEncoder(nn.Module):
    def __init__(self, token_dim: int, n_heads: int, mlp_hidden_dim: int,
                 is_causal: bool = False):
        super().__init__()
        self.is_causal = is_causal
        self.layer_norm1 = nn.LayerNorm(token_dim)
        self.layer_norm2 = nn.LayerNorm(token_dim)
        self.mha = nn.MultiheadAttention(token_dim, n_heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(token_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, token_dim)
        )

    def forward(self, x: torch.Tensor, attn_mask: Union[torch.Tensor, None]=None) -> torch.Tensor:
        if self.is_causal and attn_mask is None:
            L = x.size(1)
            attn_mask = torch.triu(
                torch.full((L, L), float("-inf"), device=x.device), diagonal=1
            )
        elif attn_mask is not None:
            attn_mask = attn_mask.to(x.device)
        res1 = x
        x = self.layer_norm1(x)
        x = self.mha(x, x, x, attn_mask=attn_mask)[0] + res1
        res2 = x
        x = self.layer_norm2(x)
        x = self.mlp(x) + res2
        return x

class MLPHead(nn.Module):
    def __init__(self, token_dim: int, n_classes: int):
        super().__init__()
        self.layernorm = nn.LayerNorm(token_dim)
        self.mlp = nn.Linear(token_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layernorm(x)
        x = self.mlp(x)
        return x
    
class VisionTransformer(nn.Module):
    def __init__(self, n_channels: int, token_dim: int, 
                 patch_size: int, transformer_blocks: int,
                 n_heads: int, mlp_hidden_dim: int, n_patches: int,
                 n_classes: int):
        super().__init__()
        self.patch_embedding = PatchEmbedding(n_channels, token_dim, patch_size)
        self.cls_token = nn.Parameter(torch.randn(1, 1, token_dim))
        self.position_embedding = nn.Parameter(torch.randn(1, n_patches + 1, token_dim))
        self.transformer_blocks = nn.Sequential(*[
            TransformerEncoder(token_dim, n_heads, mlp_hidden_dim)
            for _ in range(transformer_blocks)])
        self.mlp_head = MLPHead(token_dim, n_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embedding(x)
        B = x.shape[0]

        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.position_embedding

        x = self.transformer_blocks(x)
        
        x = x[:, 0]
        x = self.mlp_head(x)

        return x