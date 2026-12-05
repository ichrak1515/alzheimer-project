
import torch
from monai.networks.nets import ResNetFeatures

print("Chargement des deux modèles...")

model_pre = ResNetFeatures(
    model_name="resnet18",
    pretrained=True,
    spatial_dims=3,
    in_channels=1
)

model_random = ResNetFeatures(
    model_name="resnet18",
    pretrained=False,
    spatial_dims=3,
    in_channels=1
)

params_pre = dict(model_pre.named_parameters())
params_random = dict(model_random.named_parameters())

common = sorted(set(params_pre) & set(params_random))

different = []
identical = []

for name in common:
    if not torch.equal(params_pre[name], params_random[name]):
        different.append(name)
    else:
        identical.append(name)

print("\n========== COMPARAISON ==========")
print("Paramètres communs :", len(common))
print("Paramètres différents :", len(different))
print("Paramètres identiques :", len(identical))

if different:
    print("\nExemples de paramètres différents :")
    for name in different[:10]:
        print(name)

if different:
    print("\nLes modèles ont des poids différents.")
else:
    print("\nATTENTION : aucun paramètre différent détecté.")
