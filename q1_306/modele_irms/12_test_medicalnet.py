
import torch
from monai.networks.nets import ResNetFeatures

print("========== TEST MEDICALNET 3D ==========")
print("PyTorch:", torch.__version__)
print("CUDA:", torch.cuda.is_available())

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("\nChargement ResNet18 3D pré-entraîné...")

try:
    model = ResNetFeatures(
        model_name="resnet18",
        pretrained=True,
        spatial_dims=3,
        in_channels=1
    )

    model = model.to(device)
    model.eval()

    print("\nModèle chargé avec succès !")

    # Test avec un volume 3D artificiel
    x = torch.randn(1, 1, 96, 112, 96).to(device)

    with torch.no_grad():
        features = model(x)

    print("\nTest réussi.")
    print("Nombre de sorties:", len(features))

    for i, feature in enumerate(features):
        print(f"Feature {i}: {feature.shape}")

except Exception as e:
    print("\nERREUR :", repr(e))
