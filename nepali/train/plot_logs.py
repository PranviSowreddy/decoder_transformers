import re
import matplotlib.pyplot as plt

def plot_logs(log_file, out_file):
    steps = []
    losses = []
    val_steps = []
    val_losses = []

    with open(log_file, 'r') as f:
        for line in f:
            # Match step XXX: loss YYY
            m1 = re.search(r'step (\d+): loss ([\d.]+)', line)
            if m1:
                steps.append(int(m1.group(1)))
                losses.append(float(m1.group(2)))
            
            # Match step XXX: train loss YYY, val loss ZZZ
            m2 = re.search(r'step (\d+): train loss ([\d.]+), val loss ([\d.]+)', line)
            if m2:
                val_steps.append(int(m2.group(1)))
                val_losses.append(float(m2.group(3)))

    plt.figure(figsize=(10, 6))
    plt.plot(steps, losses, label='Train Loss (per 100 steps)', alpha=0.4, color='blue')
    plt.plot(val_steps, val_losses, label='Validation Loss (per 1000 steps)', marker='o', color='red', linewidth=2)
    plt.xlabel('Training Steps')
    plt.ylabel('Cross-Entropy Loss')
    plt.title('Model L (Nepali) Pretraining Loss Curve')
    plt.legend()
    plt.grid(True)
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    print(f"Saved plot to {out_file}")

if __name__ == "__main__":
    plot_logs('logs_l.txt', 'loss_curve_l.png')
