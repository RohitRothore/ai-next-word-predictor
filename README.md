# 🚀 AI Next Word Predictor

An AI-powered Next Word Prediction application built using **Deep Learning (LSTM)**, **TensorFlow/Keras**, and **Streamlit**. The model predicts the most probable next word based on the input text provided by the user.

## 🌐 Live Demo

https://ai-next-word-predictor-rohit.streamlit.app/

## 📂 GitHub Repository

https://github.com/RohitRothore/ai-next-word-predictor

---

## 📖 Overview

Next Word Prediction is a Natural Language Processing (NLP) task where a model predicts the next likely word in a sequence. This project uses an LSTM-based neural network trained on text data to learn language patterns and generate intelligent word predictions.

The application provides a simple and interactive web interface where users can enter text and receive AI-generated next-word suggestions in real time.

---

## ✨ Features

- 🤖 AI-powered next word prediction
- 🧠 Deep Learning model using LSTM
- ⚡ Real-time predictions
- 🎨 Interactive Streamlit UI
- 📊 Confidence score display
- 🔤 Text preprocessing and tokenization
- 🚀 Deployed on Streamlit Cloud

---

## 🛠️ Tech Stack

### Frontend
- Streamlit

### Backend
- Python

### Machine Learning
- TensorFlow
- Keras
- LSTM (Long Short-Term Memory)

### Data Processing
- NumPy
- Pickle
- Tokenizer
- Pad Sequences

---

## 🏗️ Model Architecture

```text
Input Text
    ↓
Tokenization
    ↓
Sequence Generation
    ↓
Padding
    ↓
Embedding Layer
    ↓
LSTM Layer
    ↓
Dense Layer (Softmax)
    ↓
Next Word Prediction
```

The LSTM model learns contextual relationships between words and predicts the most probable next word based on previously entered text.

---

## 📂 Project Structure

```bash
ai-next-word-predictor/
│
├── app.py
├── next_word_lstm.h5
├── tokenizer.pickle
├── requirements.txt
├── README.md
└── assets/
```

---

## ⚙️ Installation

### Clone the Repository

```bash
git clone https://github.com/RohitRothore/ai-next-word-predictor.git
cd ai-next-word-predictor
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

#### Windows

```bash
venv\Scripts\activate
```

#### Linux / Mac

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Application

```bash
streamlit run app.py
```

---

## 💻 Usage

1. Open the Streamlit application.
2. Enter a text sequence.
3. Click **Predict**.
4. The model predicts the most likely next word.
5. View confidence scores instantly.

### Example

#### Input

```text
Machine learning is
```

#### Prediction

```text
a
```

---

## 📈 Applications

- Smart Keyboards
- Text Autocomplete Systems
- Chatbots
- Search Suggestions
- Writing Assistants
- Language Modeling
- NLP Research Projects

---

## 🚀 Deployment

This application is deployed using **Streamlit Cloud**.

### Live Application

https://ai-next-word-predictor-rohit.streamlit.app/

---

## 👨‍💻 Author

### Rohit Rathore

**Full Stack Developer | MERN Stack Developer | AI Enthusiast**

- GitHub: https://github.com/RohitRothore
- LinkedIn: https://www.linkedin.com/in/rohit-rathore

---

## 🔮 Future Improvements

- GRU-based prediction model
- Transformer-based language model
- Top-K Predictions
- Sentence Generation
- Beam Search Decoding
- Multi-language Support
- User Feedback Learning

---

## ⭐ Support

If you found this project useful:

- ⭐ Star the repository
- 🍴 Fork the repository
- 📢 Share it with others

---

## 📄 License

This project is licensed under the MIT License.

---

### Made with ❤️ by Rohit Rathore
