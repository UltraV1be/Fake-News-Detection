# 🗞️ Fake News Detection using Machine Learning

Hello! 👋 This is my project for learning how to use Machine Learning in Data Science. As a data science learner, I wanted to understand how Natural Language Processing (NLP) works, so I built a model that can accurately detect whether a piece of news is real or fake to help stop the spread of misinformation online. 

In addition to just training the model, I also built a beautiful web interface to interact with it, showing off some Full-Stack integrations using Python (Flask) with modern web design. 

---

## 💡 What I Learned
Through this project, I gained hands-on experience with:
1. **Data Preprocessing with Pandas:** How to deal with multiple CSVs, combine them, label them, and shuffle datasets for more reliable training.
2. **Text Vectorization:** Learning how algorithms understand text using **TF-IDF** (Term Frequency-Inverse Document Frequency) from Scikit-Learn.
3. **Training NLP Classifiers:** Implementing Logistic Regression, which turned out to be incredibly fast and achieved an accuracy of ~**98.7%**! 
4. **Model Deployment:** Learning how to save models with `joblib` so they don't have to be re-trained on every run.
5. **Web Development:** Creating a clean, glassmorphism UI from scratch and connecting it dynamically to the ML model using Flask.

---

## 🗂️ The Dataset
The dataset contains two files:
* `True.csv`: Contains articles and news headlines that are genuine and real.
* `Fake.csv`: Contains hoaxes, fake news, and highly biased articles.

During my preprocessing phase in `train.py`, I combined the `Title` and `Text` of the news to provide maximum context to the model. I labeled **True News** as `1` and **Fake News** as `0`. 

---

## 🛠️ Step-By-Step Setup & How To Run

If you want to try running my project on your own machine, follow these steps:

### 1. Requirements
Make sure you have Python installed. You will need to install these libraries:
```bash
pip install pandas scikit-learn flask joblib
```

### 2. Train the Model
Since it takes a few seconds to train on all the text, run my training script first. It will process the CSV data, split it into training and testing sets, train the model, test the accuracy, and save the logic (`model.pkl` and `vectorizer.pkl`) to your folder!

```bash
python train.py
```

### 3. Run the Web Interface
Once the model is trained and saved, you can boot up the Flask Web Application by running:

```bash
python app.py
```

This will run a local server in your terminal. Open your web browser and go to:
**http://127.0.0.1:5000**

You will see the beautiful frontend UI! You can go ahead and paste any news headline or text into it to see if the Machine Learning algorithm predicts it as **Fake** or **Real**.

---

## 🚀 Future Improvements (What's Next?)
As I keep learning data science, I hope to eventually improve this project by:
- Trying Deep Learning architectures like LSTMs or BERT models to understand context better.
- Using active learning to let the users correct the model to constantly improve it.
- Sourcing live-news data directly from the web instead of a CSV dataset.

Thanks for checking out my project! 📉 🤖
