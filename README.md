# SHL AI Assessment Recommender

An AI-powered conversational recommendation system that suggests the most relevant SHL assessments based on natural language hiring requirements.

The application combines TF-IDF semantic retrieval with Groq LLM to provide grounded recommendations from the official SHL product catalog.

---

# Features

- Conversational SHL Assessment Recommendation
- Natural Language Hiring Query Support
- TF-IDF Semantic Retrieval
- Groq LLM Integration
- Multi-turn Conversation Support
- Recommendation Validation Against SHL Catalog
- FastAPI REST API
- Interactive Swagger Documentation
- Render Deployment

---

# Tech Stack

- Python 3.11
- FastAPI
- Uvicorn
- Groq API
- Scikit-learn
- Requests
- Pydantic

---

# Project Structure

```text
SHL-AI-Recommender/
│
├── main.py
├── requirements.txt
├── render.yaml
├── README.md
├── approach_document.md
├── sample_conversations/
├── sample_conversations.zip
└── test_local.py
```

---

# Installation

Clone the repository

```bash
git clone https://github.com/Arnav00747/SHL-AI-Recommender.git
```

Move into the project

```bash
cd SHL-AI-Recommender
```

Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment

### Windows

```bash
.venv\Scripts\activate
```

### Linux / macOS

```bash
source .venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# Environment Variables

Create a `.env` file in the project root.

```env
GROQ_API_KEY=your_groq_api_key
```

Generate your API key from:

https://console.groq.com/keys

---

# Run Locally

Start the server

```bash
uvicorn main:app --reload
```

Application

```
http://127.0.0.1:8000
```

Swagger UI

```
http://127.0.0.1:8000/docs
```

Health Check

```
http://127.0.0.1:8000/health
```

---

# API Endpoints

| Method | Endpoint | Description |
|---------|----------|-------------|
| GET | `/` | Root endpoint |
| GET | `/health` | Health check |
| POST | `/chat` | SHL assessment recommendation |
| GET | `/docs` | Swagger UI |

---

# Example Request

### POST `/chat`

```json
{
  "messages": [
    {
      "role": "user",
      "content": "I need an assessment for a software engineer with Java and Python skills."
    }
  ]
}
```

---

# Example Response

```json
{
  "reply": "For a Java developer with Python experience, I recommend the following assessments.",
  "recommendations": [
    {
      "name": "Java 8 (New)",
      "url": "https://www.shl.com/products/product-catalog/view/java-8-new/",
      "test_type": "K"
    },
    {
      "name": "Python (New)",
      "url": "https://www.shl.com/products/product-catalog/view/python-new/",
      "test_type": "K"
    }
  ],
  "end_of_conversation": false
}
```

---

# Live Demo

### Base URL

https://shl-ai-recommender-ijhv.onrender.com

### Swagger UI

https://shl-ai-recommender-ijhv.onrender.com/docs

### Health Check

https://shl-ai-recommender-ijhv.onrender.com/health

---

# Deployment

The application is deployed on **Render**.

Start command

```bash
uvicorn main:app --host 0.0.0.0 --port $PORT
```

---

# Assignment Highlights

- Conversational AI for SHL Assessment Recommendation
- TF-IDF Based Semantic Retrieval
- Groq LLM Integration
- Recommendation Validation Against Official SHL Catalog
- FastAPI REST API
- Multi-turn Conversation Support
- Public Deployment on Render
- Interactive API Documentation

---

# Author

**Arnav Kumar**

GitHub

https://github.com/Arnav00747

Repository

https://github.com/Arnav00747/SHL-AI-Recommender

---

# License

This project was developed as part of the **SHL AI Intern Take-home Assignment**.
