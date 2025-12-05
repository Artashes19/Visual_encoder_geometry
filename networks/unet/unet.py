import segmentation_models_pytorch as smp
import torch
import torch.nn as nn


class UNetModel(nn.Module):
    
    def __init__(self, n_channels, resnet_size: int):
        super(UNetModel, self).__init__()
        
        self.unet = smp.Unet(
            encoder_name=f"resnet{resnet_size}",
            encoder_weights="imagenet",
            in_channels=n_channels,
            classes=1,
            activation=None
        )
        
        # Modify first conv layer to accept n_channels input
        with torch.no_grad():
            original_conv = self.unet.encoder.conv1
            original_weights = original_conv.weight.data[:, :3, :, :].clone()
            
            new_conv = nn.Conv2d(
                in_channels=n_channels,
                out_channels=original_conv.out_channels,
                kernel_size=original_conv.kernel_size,
                stride=original_conv.stride,
                padding=original_conv.padding,
                bias=(original_conv.bias is not None)
            )
            
            new_conv.weight.data[:, :3, :, :] = original_weights
            for i in range(3, n_channels):
                new_conv.weight.data[:, i:i + 1, :, :] = original_weights.mean(dim=1, keepdim=True)
            
            if original_conv.bias is not None:
                new_conv.bias.data = original_conv.bias.data.clone()
            
            self.unet.encoder.conv1 = new_conv
    
    def forward(self, x):
        output = self.unet(x)
        output = output.squeeze(1)
        return output
