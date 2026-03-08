# Semantic Search System with Fuzzy Clustering and Semantic Cache

## Overview

This project implements a lightweight semantic search system using the **20 Newsgroups dataset**.
The system performs semantic retrieval using **vector embeddings**, **fuzzy clustering**, and a **semantic cache**, and exposes the functionality through a **FastAPI service**.

The project demonstrates how semantic similarity can be used to improve caching and search efficiency.

---

# Features

* Sentence embeddings using **Sentence Transformers**
* Vector similarity search using **FAISS**
* Fuzzy clustering using **Gaussian Mixture Models**
* Custom **semantic cache** for query reuse
* REST API implemented with **FastAPI**
* Cache statistics and management endpoints
* Cluster analysis and evaluation endpoints
* Optional cluster visualization

# Setup Instructions

## 1. Clone the repository

git clone <repository-url>
cd semantic_search_system

---

## 2. Create a virtual environment

python -m venv venv

Activate it.

Windows:

venv\Scripts\activate

Mac/Linux:

source venv/bin/activate

---

## 3. Install dependencies

pip install -r requirements.txt

---

## 4. Run the FastAPI service

uvicorn api.main:app --reload

The server will start at:

http://127.0.0.1:8000

API documentation is available at:

http://127.0.0.1:8000/docs

---

# API Endpoints

### Query Endpoint

POST /query

Example request body:

{
"query": "space missions"
}

---

### Cache Statistics

GET /cache/stats

Returns:

* total cache entries
* hit count
* miss count
* hit rate

---

### Clear Cache

DELETE /cache

Clears the semantic cache.

---

### Cluster Analysis

GET /analysis/clusters

Shows sample documents from each cluster.

---

### Cluster Metrics

GET /analysis/cluster-metrics

Returns silhouette scores used to justify the number of clusters.

---

### Cache Threshold Experiment

GET /analysis/cache-threshold

Shows how different similarity thresholds affect cache performance.

---

### Cluster Visualization

GET /analysis/cluster-visualization

Returns a visualization of clusters after PCA dimensionality reduction.

---

# Dataset

The system uses the **20 Newsgroups dataset**, a collection of approximately 20,000 news posts across 20 discussion topics.

Dataset source:
UCI Machine Learning Repository

---

# Running with Docker (Optional)

Build the Docker image:

docker build -t semantic-search .

Run the container:

docker run -p 8000:8000 semantic-search

Open the API:

http://localhost:8000/docs

---

# Notes

* The semantic cache is implemented from scratch without Redis or external caching systems.
* Clustering is fuzzy (probabilistic) rather than hard assignment.
* Threshold experiments demonstrate the trade-off between cache reuse and accuracy.

---

# Author

Semantic Search System Project
