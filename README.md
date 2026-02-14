
🚒 AI-Powered Firefighting Robot using YOLOv8
📌 Overview

This project is an AI-assisted autonomous firefighting robot that detects fire in real-time using YOLOv8 object detection. The system integrates computer vision, cloud database communication, and Android-based remote control for automated monitoring and response.

🧠 System Architecture

The system consists of:

🔍 YOLOv8 model (Roboflow Inference API)

📷 Webcam / IP Camera live feed

☁️ Firebase real-time database

📱 Android control interface

🤖 Arduino-based hardware system

⚙️ Features

Real-time fire detection

Bounding box visualization with confidence score

Fire count tracking

Cloud communication via Firebase

Android-triggered prediction control

Support for Webcam and RTSP IP Camera

🛠 Tech Stack

Python

OpenCV

YOLOv8

Roboflow Inference API

Firebase Realtime Database

Arduino

Android (Kodular)

📂 Project Structure
Firefighting-Robot-YOLOv8/
│
├── src/                 # Core detection scripts
├── notebooks/           # Experimental notebook
├── android_app/         # Android control app file
├── assets/              # Demo images & outputs
├── requirements.txt
└── README.md

▶️ Installation

Clone repository:

git clone https://github.com/yourusername/Firefighting-Robot-YOLOv8.git


Install dependencies:

pip install -r requirements.txt


Create .env file and add required API keys.

▶️ Run Example

Webcam Detection:

python src/webcam_detection.py


IP Camera Detection:

python src/ip_camera_detection.py