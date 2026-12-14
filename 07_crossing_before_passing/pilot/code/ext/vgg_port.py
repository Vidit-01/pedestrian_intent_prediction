"""Keras VGG16 (include_top=False, imagenet) re-implemented in torch from the original Keras .h5 weights.
Only reads HDF5 arrays (no pickle). Preprocessing = keras.applications.vgg16.preprocess_input ('caffe' mode):
RGB -> BGR, subtract [103.939, 116.779, 123.68], no scaling.
Output = block5_pool, shape (512, 7, 7); stored by callers as (7, 7, 512) like Keras channels_last.
"""
import h5py, numpy as np, torch, torch.nn as nn

CFG = [("block1_conv1", 3, 64), ("block1_conv2", 64, 64), "M",
       ("block2_conv1", 64, 128), ("block2_conv2", 128, 128), "M",
       ("block3_conv1", 128, 256), ("block3_conv2", 256, 256), ("block3_conv3", 256, 256), "M",
       ("block4_conv1", 256, 512), ("block4_conv2", 512, 512), ("block4_conv3", 512, 512), "M",
       ("block5_conv1", 512, 512), ("block5_conv2", 512, 512), ("block5_conv3", 512, 512), "M"]
MEAN_BGR = np.array([103.939, 116.779, 123.68], np.float32)


class VGG16(nn.Module):
    def __init__(self, h5_path):
        super().__init__()
        layers, self.names = [], []
        f = h5py.File(h5_path, "r")
        for c in CFG:
            if c == "M":
                layers.append(nn.MaxPool2d(2, 2))
                continue
            name, cin, cout = c
            conv = nn.Conv2d(cin, cout, 3, padding=1)
            W = f[name][f"{name}_W_1:0"][()]          # (3,3,cin,cout) HWIO
            b = f[name][f"{name}_b_1:0"][()]
            # Keras conv is cross-correlation with HWIO kernels -> torch OIHW with no flip
            conv.weight.data = torch.from_numpy(np.ascontiguousarray(W.transpose(3, 2, 0, 1)))
            conv.bias.data = torch.from_numpy(b)
            layers += [conv, nn.ReLU(inplace=True)]
        self.net = nn.Sequential(*layers)

    def forward(self, x_bgr_minus_mean):          # (B,3,224,224) already preprocessed, BGR order
        return self.net(x_bgr_minus_mean)


def preprocess(rgb_uint8_batch):
    """rgb_uint8_batch: (B,224,224,3) uint8 -> torch float (B,3,224,224) caffe-preprocessed."""
    x = rgb_uint8_batch[..., ::-1].astype(np.float32) - MEAN_BGR
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))
