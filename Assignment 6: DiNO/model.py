import os
import torch
import torch.nn as nn

''' comment out when NOT on Newton '''
os.environ['XFORMERS_DISABLED'] = '1'
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# custom multihead attention to replace flash attention blocks
class multihead_attention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.0):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout)

    def forward(self, x):
        # (seq_len, batch_size, embed_dim)
        x = x.permute(1, 0, 2)
        attn_output, _ = self.attention(x, x, x)
        # (batch_size, seq_len, embed_dim)
        return attn_output.permute(1, 0, 2)


# DinoV2 HAR Model with FlashAttention removed
class DinoV2_HAR_NOFA(nn.Module):

    def __init__(self, num_classes=15, classifier_weights_path=None):
        super().__init__()

        # Load the pretrained DinoV2 (VIT-S)
        model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')

        # go block by block and replace the FlashAttention with MultiHead Attention
        num_heads_list = [12] * len(model.blocks)
        for i, block in enumerate(model.blocks):

            # get dims and dropout rate, copy over values
            qkv_dim = block.attn.qkv.out_features
            embed_dim = qkv_dim // 3
            num_heads = num_heads_list[i]
            dropout = block.attn.attn_drop.p

            # make new block
            new_attn = multihead_attention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout)

            # copy over weights and biases
            with torch.no_grad():

                # get weights and biases
                qkv_weights = block.attn.qkv.weight.data
                qkv_bias = block.attn.qkv.bias.data if block.attn.qkv.bias is not None else None
                proj_weights = block.attn.proj.weight.data
                proj_bias = block.attn.proj.bias.data if block.attn.proj.bias is not None else None

                # copy weights and biases
                new_attn.attention.in_proj_weight.data = qkv_weights
                if qkv_bias is not None:
                    new_attn.attention.in_proj_bias.data = qkv_bias
                new_attn.attention.out_proj.weight.data = proj_weights
                if proj_bias is not None:
                    new_attn.attention.out_proj.bias.data = proj_bias

            # update model with new attention block
            model.blocks[i].attn = new_attn

        # load pretrained dinov2 backbone
        self.feature_model = model
        self.feature_model.to(device)

        # Get output size of DinoV2
        with torch.no_grad():
            sample_input = torch.randn(1, 3, 224, 224).to(device)
            sample_output = self.feature_model(sample_input)
        out_dim = sample_output.shape[1]

        # Make linear classification head (15 outputs for 15 classes)
        self.classifier = nn.Sequential(
            nn.Linear(out_dim, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )

        # Load classifier weights if supplied
        if classifier_weights_path and os.path.exists(classifier_weights_path):
            print(f"Loading Weights from {classifier_weights_path}")
            classifier_state_dict = torch.load(classifier_weights_path)['classifier_state_dict']
            self.classifier.load_state_dict(classifier_state_dict)
        else:
            print(f"No Weights Found at {classifier_weights_path}. Using empty weights instead...")

        self.classifier.to(device)

    # Forward pass (Input --> DinoV2 --> Linear Classifier --> Output)
    def forward(self, x):
        x = self.feature_model(x)
        x = self.feature_model.norm(x)
        x = self.classifier(x)
        return x


# DinoV2 HAR Model
class DinoV2_HAR(nn.Module):

    def __init__(self, num_classes=15, classifier_weights_path=None):
        super().__init__()

        model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')

        # load pretrained DinoV2 (VIT-S)
        self.feature_model = model
        self.feature_model.to(device)

        # get output size of DinoV2
        with torch.no_grad():
            sample_input = torch.randn(1, 3, 224, 224).to(device)
            sample_output = self.feature_model(sample_input)
        out_dim = sample_output.shape[1]

        # make linear classification head (15 outputs for 15 classes)
        self.classifier = nn.Sequential(
            nn.Linear(out_dim, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )

        # load classifier weights if supplied
        if classifier_weights_path and os.path.exists(classifier_weights_path):
            print(f"Loading Weights from {classifier_weights_path}")
            classifier_state_dict = torch.load(classifier_weights_path)['classifier_state_dict']
            self.classifier.load_state_dict(classifier_state_dict)
        else:
            print(f"No Weights Found at {classifier_weights_path}. using empty weights instead...")

        self.classifier.to(device)

    # forward pass (Input --> DinoV2 --> Linear Classifier --> Output)
    def forward(self, x):
        x = self.feature_model(x)
        x = self.feature_model.norm(x)
        x = self.classifier(x)
        return x


if __name__ == '__main__':
    model = DinoV2_HAR_NOFA()
    # model = DinoV2_HAR()
    print(model)