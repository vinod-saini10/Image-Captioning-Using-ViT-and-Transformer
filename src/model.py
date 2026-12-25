
import torch
import torch.nn as nn

from torchvision.models import vit_b_16, ViT_B_16_Weights


# ============================================================
# VISION TRANSFORMER ENCODER
# ============================================================

class ViTEncoder(nn.Module):

    def __init__(self, freeze=True):
        super().__init__()

        # Load pretrained ViT-B/16
        self.net = vit_b_16(
            weights=ViT_B_16_Weights.DEFAULT
        )

        # Remove classification head
        self.net.heads = nn.Identity()

        # Freeze pretrained ViT parameters
        if freeze:
            for param in self.net.parameters():
                param.requires_grad = False

    def forward(self, images):

        # Convert image into patch embeddings
        x = self.net._process_input(images)

        # Add CLS token
        cls_token = self.net.class_token.expand(
            x.shape[0], -1, -1
        )

        x = torch.cat([cls_token, x], dim=1)

        # Extract contextualized visual features
        features = self.net.encoder(x)

        # Remove CLS token and return patch features
        return features[:, 1:, :]


# ============================================================
# IMAGE CAPTIONING MODEL
# ============================================================

class ImageCaptioner(nn.Module):

    def __init__(
        self,
        vocab_size,
        pad_idx,
        embed_dim=512,
        heads=8,
        layers=3,
        ff_dim=2048,
        dropout=0.1,
        freeze_vit=True
    ):

        super().__init__()

        self.encoder = ViTEncoder(freeze=freeze_vit)

        # Project ViT features: 768 -> 512
        self.visual = nn.Linear(768, embed_dim)

        # Word embedding layer
        self.embed = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=pad_idx
        )

        # Positional embedding
        self.pos = nn.Embedding(128, embed_dim)

        # Transformer decoder layer
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )

        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=layers
        )

        self.norm = nn.LayerNorm(embed_dim)

        # Predict next word
        self.head = nn.Linear(embed_dim, vocab_size)

        self.pad_idx = pad_idx

    # --------------------------------------------------------
    # IMAGE FEATURE EXTRACTION
    # --------------------------------------------------------

    def encode_image(self, images):

        features = self.encoder(images)

        return self.visual(features)

    # --------------------------------------------------------
    # TEXT DECODING
    # --------------------------------------------------------

    def decode(self, memory, tokens):

        sequence_length = tokens.size(1)

        if sequence_length > self.pos.num_embeddings:
            raise ValueError(
                f"Caption length {sequence_length} exceeds "
                f"maximum positional embedding size "
                f"{self.pos.num_embeddings}."
            )

        # Generate positional indices
        positions = torch.arange(
            sequence_length,
            device=tokens.device
        ).unsqueeze(0)

        # Word embedding + positional embedding
        x = self.embed(tokens) + self.pos(positions)

        # Causal mask: prevent looking at future words
        causal_mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                device=tokens.device,
                dtype=torch.bool
            ),
            diagonal=1
        )

        # Ignore padding tokens
        padding_mask = tokens.eq(self.pad_idx)

        # Transformer decoder
        output = self.decoder(
            tgt=x,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=padding_mask
        )

        output = self.norm(output)

        # Vocabulary prediction logits
        return self.head(output)

    # --------------------------------------------------------
    # COMPLETE FORWARD PASS
    # --------------------------------------------------------

    def forward(self, images, captions):

        # Extract image features
        memory = self.encode_image(images)

        # Teacher forcing:
        # Input: BOS, word1, word2...
        # Target: word1, word2, EOS
        decoder_input = captions[:, :-1]

        return self.decode(memory, decoder_input)
