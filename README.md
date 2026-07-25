# 🤖 CS50AI: Introduction to Artificial Intelligence with Python – Harvard University

This repository contains my projects, implementations, and problem set solutions for **Harvard University's CS50AI** (CS50’s Introduction to Artificial Intelligence with Python).

The course explores the concepts and algorithms at the foundation of modern artificial intelligence, diving into graph search algorithms, knowledge representation, machine learning, deep learning, and natural language processing.

---

## 📌 Core Topics & Algorithms

- **Search**: Depth-First Search (DFS), Breadth-First Search (BFS), $A^*$ Search, and Minimax algorithm with Alpha-Beta Pruning.
- **Knowledge**: Propositional Logic, Inference, Knowledge Engineering, and Model Checking.
- **Uncertainty**: Bayesian Networks, Markov Models, and Conditional Probability.
- **Optimization**: Local Search, Hill Climbing, Simulated Annealing, and Linear Programming.
- **Learning**: Supervised Learning, Nearest-Neighbor Classification, Perceptrons, Support Vector Machines (SVM), and Reinforcement Learning (Q-Learning).
- **Neural Networks**: Artificial Neural Networks, Convolutional Neural Networks (CNN), and Deep Learning with TensorFlow/Keras.
- **Language**: Natural Language Processing (NLP), $n$-grams, TF-IDF, Word Embeddings (Word2Vec), and Transformers.

---

## 📂 Repository Structure & Projects

```text
.
├── 0. Search
│   ├── degrees/          # Finding shortest path between actors (BFS)
│   └── tictactoe/        # AI Tic-Tac-Toe player using Minimax
├── 1. Knowledge
│   ├── knights/          # Solving logic puzzles using propositional logic
│   └── minesweeper/      # AI agent that plays Minesweeper
├── 2. Uncertainty
│   ├── PageRank/         # Google's PageRank algorithm implementation
│   └── heredity/         # Assessing genetic risk using Bayesian Networks
├── 3. Optimization
│   └── crosswords/       # Generating crossword puzzles using Constraint Satisfaction
├── 4. Learning
│   ├── shopping/         # Predicting online shopper intent using Nearest-Neighbor
│   └── nim/              # AI playing Nim via Reinforcement Learning (Q-Learning)
├── 5. Neural Networks
│   └── traffic/          # Identifying street signs using CNNs (TensorFlow/Keras)
└── 6. Language
    ├── parser/           # Parsing noun phrases using context-free grammars
    └── attention/        # Predicting masked words using Transformer models

```
## 🛠️ Tech Stack & Requirements
 * **Language:** Python 3.x
 * **Libraries & Tools:** tensorflow, scikit-learn, nltk, pomegranate, pygame
To set up the environment locally:
 1. Clone this repository:
   ```bash
   git clone [https://github.com/solda-rasam/cs50-Ai-projects.git](https://github.com/solda-rasam/cs50-Ai-projects.git)
   
   ```
 2. Navigate into any project directory:
   ```bash
   cd CS50AI-Projects/0.\ Search/tictactoe
   
   ```
 3. Install required packages:
   ```bash
   pip install -r requirements.txt
   
   ```
 4. Run the project:
   ```bash
   python runner.py
   
   ```
## 🛡️ Academic Integrity
> **Disclaimer:**
> The code in this repository is strictly shared for **educational and portfolio demonstration purposes**.
> If you are currently enrolled in CS50AI, please abide by Harvard's CS50 Academic Honesty Policy and refrain from copying any solutions.
