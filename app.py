from flask import Flask, request, redirect, url_for, render_template, g
import sqlite3
import os

DATABASE = os.path.join(os.path.dirname(__file__), 'db.sqlite')

app = Flask(__name__)
app.config['SECRET_KEY'] = 'dev'

# Database helpers

def get_db():
    db = getattr(g, '_database', None)
    if db is None:
        db = g._database = sqlite3.connect(DATABASE)
        db.row_factory = sqlite3.Row
    return db


@app.teardown_appcontext
def close_connection(exception):
    db = getattr(g, '_database', None)
    if db is not None:
        db.close()


def init_db():
    db = get_db()
    cursor = db.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            age INTEGER NOT NULL,
            hours REAL NOT NULL,
            score REAL
        )
    ''')
    db.commit()


# Simple linear regression using normal equations (with intercept)
# coefficients: [b0, b1, b2] for score = b0 + b1*age + b2*hours

def fit_linear_regression(records):
    # records: list of tuples (age, hours, score)
    X = []
    y = []
    for age, hours, score in records:
        if score is None:
            continue
        X.append([1.0, float(age), float(hours)])
        y.append(float(score))
    n = len(y)
    if n == 0:
        return None  # nothing to fit
    # build XTX and XTy
    # XTX is 3x3, XTy is 3x1
    XTX = [[0.0]*3 for _ in range(3)]
    XTy = [0.0]*3
    for i in range(n):
        xi = X[i]
        yi = y[i]
        for r in range(3):
            XTy[r] += xi[r]*yi
            for c in range(3):
                XTX[r][c] += xi[r]*xi[c]
    # Solve linear system XTX * beta = XTy using Gaussian elimination
    # augment matrix
    A = [row[:] + [XTy[i]] for i, row in enumerate(XTX)]

    # Gaussian elimination
    m = 3
    for i in range(m):
        # find pivot
        pivot = i
        for j in range(i, m):
            if abs(A[j][i]) > abs(A[pivot][i]):
                pivot = j
        if abs(A[pivot][i]) < 1e-12:
            return None  # singular matrix
        # swap
        if pivot != i:
            A[i], A[pivot] = A[pivot], A[i]
        # normalize
        diag = A[i][i]
        A[i] = [val/diag for val in A[i]]
        # eliminate
        for j in range(m):
            if j != i:
                factor = A[j][i]
                A[j] = [A[j][k] - factor*A[i][k] for k in range(m+1)]
    beta = [A[i][m] for i in range(m)]
    return beta


@app.route('/', methods=['GET', 'POST'])
def index():
    db = get_db()
    init_db()
    if request.method == 'POST':
        age = request.form.get('age')
        hours = request.form.get('hours')
        score = request.form.get('score')
        try:
            age_i = int(age)
            hours_f = float(hours)
            score_f = float(score) if score != '' else None
        except Exception:
            return "Entrées invalides", 400
        cursor = db.cursor()
        cursor.execute('INSERT INTO records (age, hours, score) VALUES (?, ?, ?)', (age_i, hours_f, score_f))
        db.commit()
        return redirect(url_for('index'))

    # GET
    cursor = db.cursor()
    cursor.execute('SELECT * FROM records ORDER BY id DESC LIMIT 100')
    rows = cursor.fetchall()

    # prepare data for training
    recs = [(r['age'], r['hours'], r['score']) for r in rows]
    coeffs = fit_linear_regression(recs)
    prediction = None
    if coeffs is not None:
        # default example prediction using mean of last if available
        prediction = coeffs[0]
    return render_template('index.html', records=rows, coeffs=coeffs, prediction=prediction)


@app.route('/predict', methods=['POST'])
def predict():
    db = get_db()
    age = request.form.get('age')
    hours = request.form.get('hours')
    try:
        age_i = int(age)
        hours_f = float(hours)
    except Exception:
        return "Entrées invalides", 400
    cursor = db.cursor()
    cursor.execute('SELECT * FROM records')
    rows = cursor.fetchall()
    recs = [(r['age'], r['hours'], r['score']) for r in rows]
    coeffs = fit_linear_regression(recs)
    if coeffs is None:
        return "Pas assez de données pour entraîner le modèle", 400
    b0, b1, b2 = coeffs
    pred = b0 + b1*age_i + b2*hours_f
    return render_template('result.html', prediction=pred, coeffs=coeffs, age=age_i, hours=hours_f)


if __name__ == '__main__':
    app.run(debug=True)
