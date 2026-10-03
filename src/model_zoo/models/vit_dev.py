# MiniAutonomous (2024)
import torch as th
from torch import nn
from torch.functional import Tensor

# Tensor manipulation library
from einops import rearrange
from einops.layers.torch import Rearrange, Reduce

# Local imports
from model_zoo.models.custom_layers import BaseModel


class MlpLayer(nn.Module):
    def __init__(self, dim, dim_mlp):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim_mlp),
            nn.GELU(),
            nn.Linear(dim_mlp, dim),
        )

    def forward(self, x):
        return self.mlp(x)


class Attention(nn.Module):
    def __init__(self, dim, heads = 4, dim_head = 64):
        super().__init__()
        inner_dim = dim_head *  heads
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.norm = nn.LayerNorm(dim)
        self.attend = nn.Softmax(dim = -1)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
        )

    def forward(self, x):
        x = self.norm(x)
        qkv = self.to_qkv(x).chunk(3, dim = -1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d',
                                          h = self.heads), qkv)
        dots = th.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.attend(dots)
        # attn = self.dropout(attn)
        out = th.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class Transformer(nn.Module):
    def __init__(self, dim, heads=4, dim_head=64, dim_mlp=2048):
        super().__init__()
        # Transformer encoder -> SINGLE encoder
        self.norm = nn.LayerNorm(dim)
        self.transLayers = nn.ModuleList([])
        for _ in range(heads):
            self.transLayers.append(nn.ModuleList([
                # Attention
                Attention(dim, heads, dim_head),
                # MLP output
                MlpLayer(dim, dim_mlp),
            ]))

    def forward(self, x):
        for attn, mlp in self.transLayers:
            x = attn(x) + x
            x = mlp(x) + x

        return self.norm(x)


class VitNetwork(BaseModel):
    def __init__(self, torch_device: th.device):
        super().__init__()

        # Set the device
        self._device = torch_device

        # Set the mode of the model: classifier or regression
        self.mode = 'regression'

        # Model Precision
        self.precision = 'single'
        if self.precision == 'half':
            self._dtype = th.float16
        else:
            self._dtype = th.float32

        # ViT specific properties
        self.patch_width: int = 20
        self.patch_height: int = 15
        self.embedding_output_size: int = 120
        self.heads: int = 16
        self.dim_head: int = 32
        self.dim_mlp: int = 240

        # Set the input image tensor dimension
        self.model_image_width: int = 160
        self.model_image_height: int = 120

        # Set the input image tensor dimension
        self.image_shape = (3,
                            self.model_image_height,
                            self.model_image_width)

        # Encoder layers of the network
        self.patchEmbedding_layers = None
        self.transformer = None
        self.norm = None
        self.outLayer = None

        # Define the encoder
        self.set_encoder()

    def set_encoder(self):
        """
            Define the encoder section of the ViT.
        """
        assert  self.model_image_height % self.patch_height == 0 and \
                self.model_image_width % self.patch_width == 0, \
                'Image dimensions must be divisible by the patch size.'

        self.n_patches: int = (self.model_image_height // self.patch_height) * \
                              (self.model_image_width // self.patch_width)
        self.dim_patches: int = 3 * self.patch_height * self.patch_width
        """
            Create all the required layers
        """
        # The image embedding layers
        self.patchEmbedding_layers = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)',
                       p1 = self.patch_height, p2 = self.patch_width),
            nn.LayerNorm(self.dim_patches),
            nn.Linear(self.dim_patches, self.embedding_output_size),
        ).to(self._device)

        # Transformer encoder -> SINGLE encoder
        self.transformer = Transformer(self.embedding_output_size,
                                       self.heads,
                                       self.dim_head,
                                       self.dim_mlp).to(self._device)
        self.norm = nn.LayerNorm(self.embedding_output_size).to(self._device)

        # Output
        self.outLayer = nn.Sequential(
            nn.Linear(self.embedding_output_size, 2),
            nn.SELU(),
            Reduce('batch patch target -> batch target', 'mean')
        ).to(self._device)

    def forward(self, x: Tensor) -> Tensor:
        """
            Model forward pass, simply loop over ALL the layers
        """
        x = self.patchEmbedding_layers(x)
        x = self.transformer(x)
        x = self.norm(x)
        x = self.outLayer(x)
        return x

    @property
    def vit_parameters(self):
        return {"patch_width": self.patch_width,
                "patch_height": self.patch_height,
                "embedding_output_size": self.embedding_output_size,
                "heads": self.heads,
                "dim_head": self.dim_head,
                "dim_mlp": self.dim_mlp}

    @vit_parameters.setter
    def vit_parameters(self, vit_parameters):
        self.patch_width = vit_parameters["patch_width"]
        self.patch_height = vit_parameters["patch_height"]
        self.embedding_output_size = vit_parameters["embedding_output_size"]
        self.heads = vit_parameters["heads"]
        self.dim_head = vit_parameters["dim_head"]
        self.dim_mlp = vit_parameters["dim_mlp"]
