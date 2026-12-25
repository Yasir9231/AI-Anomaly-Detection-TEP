#  AI-Based Anomaly Detection 
Real-Time Fault Diagnosis in Continuous Chemical Systems 
##  Project Overview & Objectives This project implements an industrial-grade Unsupervised Deep Learning and Machine Learning Anomaly Detection System for continuous chemical processing plant operations, benchmarked on the globally recognized Tennessee Eastman Process (TEP) dataset. 
The main objective is to detect early operational process shifts—specifically Heat Exchanger Thermal Fouling far ahead of traditional statistical alarms, preventing costly plant downtime and catastrophic equipment failures. 
##  Features & Technology Stack 
Machine Learning Models: PCA Reconstruction Autoencoder (Linear Autoencoder) & Isolation Forest.
Control Room Baseline: Traditional 3-Sigma Statistical Alarms. 
Interactive Frontend: Streamlit Web Application (`app.py`). 
Core Libraries: Python 3.12, Scikit-Learn, Pandas, NumPy, Matplotlib, Seaborn. --- 
##  System Workflow &amp; Architecture
1. Continuous Data Ingestion: 5 core plant sensor streams (Reactor Temp, Separator Pressure, Feed Flow, Cooling Water Flow, Recycle Flow).
2. 2. Feature Standardization:`StandardScaler` normalization across varying physical units.
3. 3. Latent Space Compression:Dimensionality reduction to 2 Principal Components.
4. 4. Reconstruction Error Calculation: Measuring Mean Squared Error (MSE) between original and reconstructed sensor signals to identify physical correlation breaks.
5. 5. Early Warning Trigger: Alert generation when anomaly scores cross the 80th percentile threshold. ---
6. ##  Benchmark Results &amp; Testing Performance | Anomaly Detection Method | ROC-AUC Score | First Fault Alert | Early Warning Advantage | | :--- | :---: | :---: | :---: | | Traditional 3-Sigma Alarm| 68.3% | Minute 448 | Baseline (0 mins) | | Isolation Forest | 92.1% | Minute 400 |
7.  48 Minutes Early | | PCA Reconstruction Autoencoder | 6.4%| Minute 400 |  48 Minutes Early |
8.   ### Key Performance Takeaway: The PCA Reconstruction Autoencoder achieved a 96.4% ROC-AUC score, detecting thermal fouling 48 minutes earlier than conventional control room 3-sigma alarms. ---
