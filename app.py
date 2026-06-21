
from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Classification Models
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

# Clustering Models
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

app = Flask(__name__)
CORS(app, origins=[
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "https://forge-frontend-psi.vercel.app"
])
@app.route('/api/train', methods=['POST'])
def train_model():
    # 1. Check if file is uploaded
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
        
    file = request.files['file']
    model_type = request.form.get('model_type', 'rf')
    target_column = request.form.get('target_column')

    try:
        # Load and clean data
        df = pd.read_csv(file).dropna()
        
        # ==========================================================
        # 🟢 UNSUPERVISED PIPELINE (Clustering)
        # ==========================================================
        if model_type in ['kmeans', 'dbscan']:
            # Drop all non-numeric columns, ignore target column entirely
            X = df.select_dtypes(include=['number'])
            if X.empty:
                return jsonify({'error': 'No numeric columns found for clustering.'}), 400
            
            # Normalize data so clusters form correctly
            X_scaled = StandardScaler().fit_transform(X)

            if model_type == 'kmeans':
                model = KMeans(n_clusters=3, random_state=42, n_init='auto')
                labels = model.fit_predict(X_scaled)
                display_name = "K-Means Clustering (K=3)"
            else:
                model = DBSCAN(eps=0.5, min_samples=5)
                labels = model.fit_predict(X_scaled)
                display_name = "DBSCAN Clustering"

            # Count how many data points landed in each cluster
            unique, counts = np.unique(labels, return_counts=True)
            cluster_distribution = {str(k): int(v) for k, v in zip(unique, counts)}

            return jsonify({
                'model_used': display_name,
                'task_type': 'clustering',
                'metrics': {
                    'clusters_found': len(unique),
                    'cluster_counts': cluster_distribution
                }
            })

        # ==========================================================
        # 🔵 SUPERVISED PIPELINE (Classification)
        # ==========================================================
        else:
            if not target_column or target_column not in df.columns:
                return jsonify({'error': f"Target column '{target_column}' is missing or invalid."}), 400

            # Separate features (X) and target (y)
            X = df.drop(columns=[target_column]).select_dtypes(include=['number'])
            y = df[target_column]

            if X.empty:
                return jsonify({'error': 'No numeric feature attributes found.'}), 400

            # Split into training and testing sets
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

            # Assign specific algorithm
            if model_type == 'dt':
                model = DecisionTreeClassifier(random_state=42)
                display_name = "Decision Tree (DT)"
            elif model_type == 'svm':
                model = SVC(kernel='rbf')
                display_name = "Support Vector Machine (SVM)"
            elif model_type == 'knn':
                model = KNeighborsClassifier(n_neighbors=5)
                display_name = "K-Nearest Neighbors (KNN)"
            elif model_type == 'ann':
                model = MLPClassifier(hidden_layer_sizes=(50, 25), max_iter=500, random_state=42)
                display_name = "Neural Network (ANN)"
            else:
                model = RandomForestClassifier(random_state=42)
                display_name = "Random Forest (RT)"

            # Train and Predict
            model.fit(X_train, y_train)
            preds = model.predict(X_test)

            # Calculate Accuracy Matrix
            acc = accuracy_score(y_test, preds)
            f1 = f1_score(y_test, preds, average='weighted')
            cm = confusion_matrix(y_test, preds)

            # Extract Matrix variables safely
            tp = int(cm[1][1]) if len(cm) > 1 else 0
            tn = int(cm[0][0]) if len(cm) > 0 else 0

            return jsonify({
                'model_used': display_name,
                'task_type': 'classification',
                'metrics': {
                    'accuracy': float(acc),
                    'f1_score': float(f1),
                    'confusion_matrix': {'true_positives': tp, 'true_negatives': tn}
                }
            })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("🚀 ModelForge ML Engine Routing Live...")
    app.run(host='0.0.0.0', port=5000)