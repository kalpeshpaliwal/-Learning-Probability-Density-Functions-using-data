# Learning Probability Density Function using GAN

## Project Overview
This project uses a Generative Adversarial Network (GAN) to learn the probability density function (PDF) of a transformed NO₂ concentration variable. The model learns the distribution directly from real-world air quality data without requiring the analytical formula of the distribution.

---

## Dataset
- Feature Used: NO₂ concentration  
- Preprocessing:
  - Removed missing values using `.dropna()`
  - Converted data to `float32` for PyTorch compatibility  
- Goal: Learn the transformed distribution of NO₂ values  

---

## Data Transformation
Each NO₂ value `x` is transformed into `z` using:

z = x + aᵣ × sin(bᵣ × x)

Where:

- Roll Number (r): **102317087**
- aᵣ = 0.5 × (r mod 7) = **2.5**
- bᵣ = 0.3 × ((r mod 5) + 1) = **0.9**

### Normalization
The transformed data is normalized before training:

z_norm = (z - z_mean) / z_std

This improves training stability and helps the GAN converge faster.

---

## GAN Architecture

### Generator
- Input: 1D Gaussian noise  
- Hidden Layers: Two layers with 32 neurons each  
- Activation: ReLU  
- Output: Single continuous value representing generated data  

### Discriminator
- Input: Real or generated sample  
- Hidden Layers: Two layers with 32 neurons each  
- Activation: LeakyReLU (0.2)  
- Output: Sigmoid probability indicating real or fake  

---

## Training Configuration
- Epochs: **4000**
- Batch Size: **128**
- Loss Function: Binary Cross Entropy (BCE)
- Optimizer: Adam
- Learning Rate: **0.0002**
- Device: GPU (if available) else CPU

---

## Training Process
1. Train the discriminator using real and fake samples.
2. Train the generator to fool the discriminator.
3. Repeat until the generator learns the real data distribution.

---

## PDF Approximation
After training, 10,000 samples are generated from the generator and converted back to the original scale.

### Methods Used:
- **Histogram Comparison:** Shows overlap between real and generated distributions.
- **Kernel Density Estimation (KDE):** Produces a smooth curve to estimate the probability density function.

---

## Results
- The GAN successfully learned the transformed NO₂ distribution.
- Generated samples closely match the real data.
- Training remained stable without major divergence.
- Major distribution patterns were captured effectively.

---

## Data Flow
CSV File → Extract NO₂ → Remove NaN → Apply Transformation  
→ Normalize Data → Train GAN → Generate Samples → Estimate PDF  

---

## Conclusion
This project demonstrates that GANs can effectively learn complex probability distributions directly from data without knowing their mathematical form. Even with a simple neural network architecture, the model successfully approximated the transformed NO₂ distribution, proving GANs to be a powerful tool for generative modeling and distribution learning.
