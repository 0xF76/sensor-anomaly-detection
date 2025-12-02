# Sensor Anomaly Detection Using 1D Convolutional Autoencoder
An end-to-end pipeline for detecting sensor anomalies and early degradation in turbofan engines using the NASA CMAPS dataset and a 1D Convolutional Autoencoder (AE).
The goal is to learn normal engine behavior from healthy data and use reconstruction error to detect deviations long before failure occurs.

## Overview
This project implements an unsupervised anomaly-detection pipeline:
1. Download CMAPS dataset using KaggleHub
2. Preprocess data
    - standardize sensors per engine
    - compute RUL labels
3. Create sliding windows
4. Train a 1D CNN Autoencoder
5. Compute reconstruction errors
6. Select anomaly threshold
7. Detect anomalies
8. Visualize error vs RUL


## Results & Plots
![MSE over epochs](plots/mse_over_epochs.png)

![Reconstruction error distribution](plots/reconstruction_error_distribution.png)

![Anomaly detection](plots/anomaly_threshold.png)

