
import torch
from monai.networks.nets import resnet18

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("MONAI : test ResNet18 3D")

print("\nChargement avec pretrained=True")

model_pretrained = resnet18(
    pretrained=True,
    spatial_dims=3,
    n_input_channels=1,
    feed_forward=False,
    shortcut_type="A",
    bias_downsample=True,
)

print("\nChargement avec pretrained=False")

model_random = resnet18(
    pretrained=False,
    spatial_dims=3,
    n_input_channels=1,
    feed_forward=False,
    shortcut_type="A",
    bias_downsample=True,
)

w1 = model_pretrained.conv1.weight.detach().cpu()
w2 = model_random.conv1.weight.detach().cpu()

print("\n========== COMPARAISON CONV1 ==========")
print("Shape :", tuple(w1.shape))
print("Poids identiques :", torch.equal(w1, w2))
print("Différence absolue moyenne :", torch.abs(w1 - w2).mean().item())

model_pretrained = model_pretrained.to(DEVICE).eval()
x = torch.randn(1, 1, 96, 112, 96).to(DEVICE)

with torch.inference_mode():
    output = model_pretrained(x)

print("\n========== TEST SORTIE ==========")
print("Shape sortie :", tuple(output.shape))
print("Valeurs finies :", bool(torch.isfinite(output).all()))

del model_pretrained, model_random

if torch.cuda.is_available():
    torch.cuda.empty_cache()
