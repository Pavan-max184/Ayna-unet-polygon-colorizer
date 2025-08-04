
# 🧩 Ayna Assignment – Conditional UNet for Polygon Colorization

This project implements a **UNet-based image-to-image translation model** that takes a **grayscale polygon image** and a **color name** as input, and generates a **colored polygon** image filled with the specified color.

> ✅ Built using PyTorch and tracked using [Weights & Biases (wandb)](https://wandb.ai)

---

## 📌 Problem Statement

Given:
- A grayscale image of a polygon (e.g., triangle, square, hexagon)
- A color name (e.g., `"red"`, `"blue"`)

The task is to generate a corresponding image of the **polygon filled with the specified color**.

---

## 📁 Dataset

Download: [Google Drive Link](https://drive.google.com/uc?id=1QXLgo3ZfQPorGwhYVmZUEWO_sU3i1pHM)

Structure:
```
dataset/
├── training/
│   ├── inputs/         # Grayscale polygon images
│   ├── outputs/        # Colored polygon images
│   └── data.json       # Maps input → output + color
└── validation/
    ├── inputs/
    ├── outputs/
    └── data.json
```

Each `data.json` file contains mappings like:
```json
{
  "input_polygon": "triangle_1.png",
  "colour": "blue",
  "output_image": "triangle_1_colored.png"
}
```

---

## 🏗️ Model Overview

We implemented a custom **Conditional UNet** architecture:
- **Encoder-Decoder UNet** with skip connections
- **Color conditioning** using an **outer-product embedding trick**
- **Auxiliary color classifier** to predict the class label from bottleneck features

### Conditioning Strategy:
- Convert color name (e.g. `"red"`) to a one-hot vector of length 10
- Project using a linear layer → 128-dim vector
- Outer product: (128 × 1) × (1 × 128) → (128 × 128)
- Used as a second input channel alongside the grayscale polygon

---

## 🔧 Training Configuration

| Parameter        | Value           |
|------------------|------------------|
| Epochs           | 150              |
| Batch Size       | 8                |
| Image Size       | 128 × 128        |
| Learning Rate    | 1e-3             |
| Loss             | L1 + 0.2 × CE    |
| Conditioning     | Outer Product    |
| Optimizer        | Adam             |
| Color Classes    | 10 (one-hot)     |

Loss Function:
- **L1 Loss** for pixel-wise image similarity
- **CrossEntropy Loss** for color classification

---

## 📊 WandB Tracking

Training and evaluation metrics were logged using [Weights & Biases](https://wandb.ai):

🔗 [WandB Project Link](https://wandb.ai/YOUR_ENTITY/ayna-unet-public) *(replace with your actual link)*

- Real-time loss tracking
- Sample prediction visualizations per epoch
- Model insights and comparisons

---

## 🧪 Inference Pipeline

Run predictions directly in **Google Colab**:
```python
input_tensor = load_image("polygon.png")
color_vector = one_hot("blue")

with torch.no_grad():
    pred_output, _ = model(input_tensor, color_vector)
```

Outputs:
- Input grayscale polygon
- Predicted colored polygon
- Ground truth comparison

---

## 🖼️ Sample Output

| Input Image | Model Output | Ground Truth |
|-------------|--------------|--------------|
| ![](assets/input.png) | ![](assets/output.png) | ![](assets/groundtruth.png) |

---

## 🧠 Key Learnings & Insights

- Conditioning via **outer product** allowed richer interaction between spatial and semantic inputs.
- **Auxiliary classifier** improved color fidelity, especially in ambiguous scenarios.
- Adding **CrossEntropy loss** helped correct semantic mismatches in earlier epochs.
- Using **wandb** made it easy to debug, visualize failures, and compare models.

---

## ⚠️ Failure Modes & Improvements

| ✅ Worked Well                   | ❌ Failure Modes                  |
|----------------------------------|-----------------------------------|
| Clean shapes with distinct color | Close shades (e.g., yellow vs green) confused occasionally |
| Model output sharp and accurate  | Slight border bleeding in some polygons |
| Color-conditioned generalization | Poor with noisy or occluded input shapes |

**Planned Improvements:**
- Data augmentation: rotation, scaling, brightness
- SSIM/Dice loss for better perceptual quality
- Try ResUNet-style backbone or pre-trained encoder

---

## 🧰 Installation & Usage

### ✅ 1. Install dependencies
```bash
pip install torch torchvision matplotlib pillow wandb
```

### ✅ 2. Download dataset
```bash
gdown https://drive.google.com/uc?id=1QXLgo3ZfQPorGwhYVmZUEWO_sU3i1pHM -O polygon_dataset.zip
unzip polygon_dataset.zip
```

### ✅ 3. Run training
Open and run `Ayna_Assignment.ipynb` in **Google Colab**. It:
- Loads data
- Trains model
- Logs metrics
- Visualizes predictions

---

## 📚 References

- [UNet Paper](https://arxiv.org/abs/1505.04597)
- [Hugging Face Conditional UNet](https://huggingface.co/docs/diffusers/api/models/unet2d)
- [Weights & Biases Documentation](https://docs.wandb.ai)

---

## 👨‍💻 Author

**Jack Sparrow**  
🔗 GitHub: [github.com/jack-sparrow](https://github.com/jack-sparrow)  
📧 Email: jack@example.com

---

## ✅ Deliverables

- [x] Custom UNet implementation with conditional inputs
- [x] Training notebook with wandb tracking
- [x] Sample visualizations and analysis
- [x] This `README.md` file
- [x]wandb project link
