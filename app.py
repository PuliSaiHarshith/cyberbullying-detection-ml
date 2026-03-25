import tkinter as tk
from tkinter import ttk
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# =========================
# Embedded dataset
# =========================
data = [
    ('moron', 1),
    ('happy day', 0),
    ('no one likes you', 1),
    ('pathetic', 1),
    ('shut up', 1),
    ('well done', 0),
    ('loser', 1),
    ('no one likes you', 1),
    ('no one likes you', 1),
    ('fantastic', 0),
    ('loser', 1),
    ('keep going', 0),
    ('worst person ever', 1),
    ('keep going', 0),
    ('happy day', 0),
    ('you are awesome', 0),
    ('shut up', 1),
    ('happy day', 0),
    ('you are dumb', 1),
    ('moron', 1),
    ('loser', 1),
    ('amazing work', 0),
    ('i love this', 0),
    ('i hate you', 1),
    ('worst person ever', 1),
    ('pathetic', 1),
    ('great job', 0),
    ('worst person ever', 1),
    ('go away', 1),
    ('loser', 1),
    ('you are stupid', 1),
    ('great job', 0),
    ('so proud', 0),
    ('so proud', 0),
    ('you are awesome', 0),
    ('fantastic', 0),
    ('so proud', 0),
    ('i love this', 0),
    ('you are stupid', 1),
    ('brilliant work', 0),
    ('shut up', 1),
    ('idiot', 1),
    ('pathetic', 1),
    ('you are dumb', 1),
    ('you are dumb', 1),
    ('you are stupid', 1),
    ('i hate you', 1),
    ('so proud', 0),
    ('brilliant work', 0),
    ('good work', 0),
    ('pathetic', 1),
    ('pathetic', 1),
    ('happy day', 0),
    ('great job', 0),
    ('you are stupid', 1),
    ('nice effort', 0),
    ('you are awesome', 0),
    ('well done', 0),
    ('so proud', 0),
    ('worst person ever', 1),
    ('brilliant work', 0),
    ('great job', 0),
    ('worst person ever', 1),
    ('i hate you', 1),
    ('idiot', 1),
    ('loser', 1),
    ('i love this', 0),
    ('go away', 1),
    ('you are dumb', 1),
    ('you are dumb', 1),
    ('nice effort', 0),
    ('useless fellow', 1),
    ('shut up', 1),
    ('keep going', 0),
    ('great job', 0),
    ('great job', 0),
    ('worst person ever', 1),
    ('nice effort', 0),
    ('shut up', 1),
    ('fantastic', 0),
    ('useless fellow', 1),
    ('i hate you', 1),
    ('i love this', 0),
    ('you are stupid', 1),
    ('go away', 1),
    ('i hate you', 1),
    ('useless fellow', 1),
    ('pathetic', 1),
    ('nice effort', 0),
    ('moron', 1),
    ('good work', 0),
    ('you are dumb', 1),
    ('so proud', 0),
    ('you are stupid', 1),
    ('fantastic', 0),
    ('i love this', 0),
    ('happy day', 0),
    ('i hate you', 1),
    ('brilliant work', 0),
    ('you are stupid', 1),
    ('brilliant work', 0),
    ('you are awesome', 0),
    ('good work', 0),
    ('loser', 1),
    ('idiot', 1),
    ('you are awesome', 0),
    ('no one likes you', 1),
    ('loser', 1),
    ('no one likes you', 1),
    ('shut up', 1),
    ('nice effort', 0),
    ('i love this', 0),
    ('worst person ever', 1),
    ('amazing work', 0),
    ('useless fellow', 1),
    ('so proud', 0),
    ('moron', 1),
    ('worst person ever', 1),
    ('loser', 1),
    ('no one likes you', 1),
    ('loser', 1),
    ('great job', 0),
    ('useless fellow', 1),
    ('good work', 0),
    ('so proud', 0),
    ('amazing work', 0),
    ('useless fellow', 1),
    ('nice effort', 0),
    ('shut up', 1),
    ('amazing work', 0),
    ('great job', 0),
    ('you are dumb', 1),
    ('go away', 1),
    ('well done', 0),
    ('fantastic', 0),
    ('i hate you', 1),
    ('well done', 0),
    ('no one likes you', 1),
    ('good work', 0),
    ('you are dumb', 1),
    ('great job', 0),
    ('you are awesome', 0),
    ('idiot', 1),
    ('happy day', 0),
    ('keep going', 0),
    ('well done', 0),
    ('good work', 0),
    ('useless fellow', 1),
    ('moron', 1),
    ('amazing work', 0),
    ('moron', 1),
    ('i hate you', 1),
    ('great job', 0),
    ('useless fellow', 1),
    ('brilliant work', 0),
    ('well done', 0),
    ('moron', 1),
    ('you are awesome', 0),
    ('fantastic', 0),
    ('i love this', 0),
    ('i love this', 0),
    ('no one likes you', 1),
    ('go away', 1),
    ('great job', 0),
    ('i love this', 0),
    ('amazing work', 0),
    ('pathetic', 1),
    ('well done', 0),
    ('brilliant work', 0),
    ('i love this', 0),
    ('idiot', 1),
    ('fantastic', 0),
    ('fantastic', 0),
    ('amazing work', 0),
    ('nice effort', 0),
    ('nice effort', 0),
    ('fantastic', 0),
    ('moron', 1),
    ('keep going', 0),
    ('well done', 0),
    ('fantastic', 0),
    ('you are awesome', 0),
    ('nice effort', 0),
    ('fantastic', 0),
    ('happy day', 0),
    ('i hate you', 1),
    ('so proud', 0),
    ('pathetic', 1),
    ('amazing work', 0),
    ('amazing work', 0),
    ('amazing work', 0),
    ('well done', 0),
    ('great job', 0),
    ('loser', 1),
    ('i love this', 0),
    ('happy day', 0),
    ('idiot', 1),
    ('great job', 0),
    ('useless fellow', 1),
    ('you are stupid', 1),
    ('good work', 0),
    ('i love this', 0),
    ('go away', 1),
    ('no one likes you', 1),
    ('idiot', 1),
    ('idiot', 1),
    ('good work', 0),
    ('happy day', 0),
    ('idiot', 1),
    ('worst person ever', 1),
    ('i love this', 0),
    ('pathetic', 1),
    ('idiot', 1),
    ('you are awesome', 0),
    ('you are stupid', 1),
    ('amazing work', 0),
    ('good work', 0),
    ('pathetic', 1),
    ('no one likes you', 1),
    ('brilliant work', 0),
    ('shut up', 1),
    ('keep going', 0),
    ('loser', 1),
    ('you are dumb', 1),
    ('worst person ever', 1),
    ('idiot', 1),
    ('shut up', 1),
    ('well done', 0),
    ('brilliant work', 0),
    ('nice effort', 0),
    ('moron', 1),
    ('i love this', 0),
    ('no one likes you', 1),
    ('idiot', 1),
    ('amazing work', 0),
    ('you are stupid', 1),
    ('keep going', 0),
    ('keep going', 0),
    ('keep going', 0),
    ('go away', 1),
    ('go away', 1),
    ('pathetic', 1),
    ('worst person ever', 1),
    ('idiot', 1),
    ('nice effort', 0),
    ('loser', 1),
    ('moron', 1),
    ('brilliant work', 0),
    ('useless fellow', 1),
    ('you are awesome', 0),
    ('so proud', 0),
    ('nice effort', 0),
    ('you are dumb', 1),
    ('good work', 0),
    ('you are awesome', 0),
    ('loser', 1),
    ('moron', 1),
    ('good work', 0),
    ('brilliant work', 0),
    ('great job', 0),
    ('i hate you', 1),
    ('so proud', 0),
    ('happy day', 0),
    ('nice effort', 0),
    ('amazing work', 0),
    ('brilliant work', 0),
    ('you are stupid', 1),
    ('well done', 0),
    ('moron', 1),
    ('happy day', 0),
    ('loser', 1),
    ('you are dumb', 1),
    ('nice effort', 0),
    ('happy day', 0),
    ('keep going', 0),
    ('keep going', 0),
    ('i hate you', 1),
    ('good work', 0),
    ('fantastic', 0),
    ('so proud', 0),
    ('useless fellow', 1),
    ('you are stupid', 1),
    ('i hate you', 1),
    ('shut up', 1),
    ('you are dumb', 1),
    ('keep going', 0),
    ('moron', 1),
    ('keep going', 0),
    ('great job', 0),
    ('brilliant work', 0),
    ('useless fellow', 1),
    ('shut up', 1),
    ('shut up', 1),
    ('you are dumb', 1),
    ('you are dumb', 1),
    ('so proud', 0),
    ('so proud', 0),
    ('useless fellow', 1),
    ('loser', 1),
    ('go away', 1),
    ('go away', 1),
    ('go away', 1),
    ('pathetic', 1),
    ('i hate you', 1),
    ('nice effort', 0),
    ('no one likes you', 1),
    ('happy day', 0),
    ('happy day', 0),
    ('good work', 0),
    ('you are awesome', 0),
    ('you are stupid', 1),
    ('so proud', 0),
    ('go away', 1),
    ('no one likes you', 1),
    ('useless fellow', 1),
    ('amazing work', 0),
    ('shut up', 1),
    ('fantastic', 0),
    ('moron', 1),
    ('pathetic', 1),
    ('brilliant work', 0),
    ('i love this', 0),
    ('worst person ever', 1),
    ('well done', 0),
    ('keep going', 0),
    ('good work', 0),
    ('fantastic', 0),
    ('i hate you', 1),
    ('you are awesome', 0),
    ('you are stupid', 1),
    ('fantastic', 0),
    ('shut up', 1),
    ('keep going', 0),
    ('go away', 1),
    ('good work', 0),
    ('useless fellow', 1),
    ('amazing work', 0),
    ('worst person ever', 1),
    ('idiot', 1),
    ('well done', 0),
    ('pathetic', 1),
    ('moron', 1),
    ('brilliant work', 0),
    ('go away', 1),
    ('well done', 0),
    ('pathetic', 1),
    ('you are awesome', 0),
    ('idiot', 1),
    ('you are stupid', 1),
    ('you are awesome', 0),
    ('happy day', 0),
    ('i hate you', 1),
    ('no one likes you', 1),
    ('you are dumb', 1),
    ('shut up', 1),
    ('worst person ever', 1),
    ('go away', 1),
    ('no one likes you', 1),
    ('well done', 0),
    ('worst person ever', 1),
]


df = pd.DataFrame(data, columns=['text','label'])

# =========================
# Train models (once at startup)
# =========================
X_train, X_test, y_train, y_test = train_test_split(df['text'], df['label'], test_size=0.2, random_state=42)

vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=200),
    "SVM": SVC(),
    "Random Forest": RandomForestClassifier(),
    "MLP Neural Network": MLPClassifier(max_iter=300)
}

best_model = None
best_acc = 0.0
acc_text_lines = []

for name, model in models.items():
    model.fit(X_train_vec, y_train)
    preds = model.predict(X_test_vec)
    acc = accuracy_score(y_test, preds)
    acc_text_lines.append(f"{name} Accuracy: {acc:.3f}")
    if acc > best_acc:
        best_acc = acc
        best_model = model

# =========================
# GUI
# =========================
root = tk.Tk()
root.title("Cyberbullying Detection (ML GUI)")
root.geometry("600x420")
root.resizable(False, False)

title = ttk.Label(root, text="Cyberbullying Detection", font=("Segoe UI", 18, "bold"))
title.pack(pady=10)

frame = ttk.Frame(root, padding=10)
frame.pack(fill="both", expand=True)

input_label = ttk.Label(frame, text="Enter a comment:")
input_label.pack(anchor="w", pady=(0,5))

text_var = tk.StringVar()
entry = ttk.Entry(frame, textvariable=text_var, width=70)
entry.pack(pady=(0,10))

result_var = tk.StringVar(value="Result will appear here")
result_label = ttk.Label(frame, textvariable=result_var, font=("Segoe UI", 12, "bold"))
result_label.pack(pady=(10,10))

acc_title = ttk.Label(frame, text="Model Accuracies:", font=("Segoe UI", 11, "bold"))
acc_title.pack(anchor="w", pady=(10,5))

acc_text = tk.Text(frame, height=8, width=70)
acc_text.pack()
acc_text.insert("1.0", "\n".join(acc_text_lines))
acc_text.configure(state="disabled")

best_label = ttk.Label(frame, text=f"Best Model Selected: {type(best_model).__name__} (Acc: {best_acc:.3f})")
best_label.pack(pady=(10,5))

def predict_text():
    user_text = text_var.get().strip()
    if not user_text:
        result_var.set("Please enter a comment.")
        return
    vec = vectorizer.transform([user_text])
    pred = best_model.predict(vec)[0]
    if pred == 1:
        result_var.set("⚠️ Bullying detected")
    else:
        result_var.set("✅ Not bullying")

btn = ttk.Button(frame, text="Predict", command=predict_text)
btn.pack(pady=10)

# Enter key triggers prediction
def on_enter(event):
    predict_text()

root.bind('<Return>', on_enter)

footer = ttk.Label(root, text="Models: NB, LR, SVM, RF, MLP | Features: TF-IDF")
footer.pack(pady=5)

root.mainloop()
