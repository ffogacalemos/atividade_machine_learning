
"""
main.py - orchestration script
Trains CNN, convolutional cGAN and convolutional InfoGAN, evaluates and saves images.
"""
import torch
import torch.nn.functional as F
from data import get_mnist_loaders
from train.train_cnn import train_cnn
from train.train_cgan import train_cgan
from train.train_infogan import train_infogan
from metrics.evaluate import evaluate_gan
from utils.plotting import save_grid

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    print("Device:", DEVICE)
    train_loader, test_loader = get_mnist_loaders(batch_size=128)

    # 1) Train CNN classifier
    print("\\n== Training CNN ==")
    cnn = train_cnn(train_loader, DEVICE, epochs=3)
    # evaluate CNN on test set (quick)
    cnn.eval()
    correct = total = 0
    with torch.no_grad():
        for x,y in test_loader:
            x,y = x.to(DEVICE), y.to(DEVICE)
            preds = cnn(x).argmax(1)
            correct += (preds==y).sum().item()
            total += y.size(0)
    print(f"CNN accuracy: {correct/total:.4f}")

    # 2) Train convolutional cGAN
    print("\\n== Training convolutional cGAN ==")
    G_cgan = train_cgan(train_loader, DEVICE, latent_dim=100, epochs=5)

    # 3) Train convolutional InfoGAN
    print("\\n== Training convolutional InfoGAN ==")
    G_info = train_infogan(train_loader, DEVICE, latent_dim=62, cat_dim=10, cont_dim=2, epochs=5)

    # 4) Generate samples and evaluate
    print("\\n== Generating samples and evaluating ==")
    # cGAN samples (conditional)
    z = torch.randn(64, 100, device=DEVICE)
    labels = torch.tensor([i%10 for i in range(64)], device=DEVICE)
    fake_cgan = G_cgan(z, labels)
    save_grid(fake_cgan.cpu(), "outputs/fake_cgan.png", nrow=8)

    # InfoGAN samples
    z = torch.randn(64, 62, device=DEVICE)
    c_cat = torch.zeros(64,10, device=DEVICE).scatter_(1, torch.tensor([i%10 for i in range(64)], device=DEVICE).unsqueeze(1), 1.0)
    c_cont = torch.zeros(64,2, device=DEVICE)
    fake_info = G_info(z, c_cat, c_cont)
    save_grid(fake_info.cpu(), "outputs/fake_info.png", nrow=8)

    # Evaluate metrics
    metrics_cgan = evaluate_gan(G_cgan, train_loader, DEVICE, latent_dim=100, conditional=True, n_samples=2000)
    metrics_info = evaluate_gan(G_info, train_loader, DEVICE, latent_dim=62, conditional=False, n_samples=2000)

    print("\\ncGAN metrics:", metrics_cgan)
    print("InfoGAN metrics:", metrics_info)
    print("\\nOutputs saved to outputs/")

if __name__ == "__main__":
    main()
