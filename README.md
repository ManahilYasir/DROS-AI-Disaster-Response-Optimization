# DROS AI - Disaster Response Optimization System

## Overview

DROS AI is an Artificial Intelligence based emergency response optimization framework that combines Natural Language Processing and Genetic Algorithm optimization.

The system automatically detects disaster-related reports and optimizes rescue resource allocation.


## AI Modules

### 1. NLP Disaster Detection

- Processes incoming emergency text reports
- Uses TF-IDF feature extraction
- Classifies disaster vs non-disaster events


### 2. Genetic Algorithm Optimization

Optimizes rescue deployment based on:

- Distance
- Disaster priority
- Vehicle compatibility


## Features

- Disaster text classification
- Emergency priority prediction
- Rescue unit allocation
- A* and BFS pathfinding
- Genetic Algorithm optimization
- Streamlit interactive dashboard
- Automated PDF reports
- Performance benchmarking


## Technologies

Python

AI:
- Natural Language Processing
- Machine Learning
- Genetic Algorithm

Libraries:
- Scikit-Learn
- Pandas
- NumPy
- Streamlit
- Joblib
- SciPy


## System Workflow

Emergency Text

↓

NLP Classification

↓

Priority Calculation

↓

Genetic Algorithm

↓

Optimal Rescue Assignment

↓

Response Dashboard


## Performance

Classification Results:

Precision: 0.905

Recall: 0.890

F1 Score: 0.895


## Installation


Clone repository:

git clone YOUR_LINK


Install dependencies:

pip install -r requirements.txt


Run application:

streamlit run src/app.py


## Future Improvements

- Real-time GIS integration
- Transformer based disaster detection
- Multi-vehicle cooperative deployment
