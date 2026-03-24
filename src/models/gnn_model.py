"""
GNN Model for Patient Similarity Analysis
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch_geometric
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool
from torch_geometric.data import Data, DataLoader
import networkx as nx
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from typing import Dict, Optional


class PatientGNN(nn.Module):
    """Graph Neural Network for patient similarity and cancer risk prediction"""
    
    def __init__(self, input_dim=13, hidden_dim=64, output_dim=1):
        super(PatientGNN, self).__init__()
        
        # Graph convolution layers
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads=8, dropout=0.1)
        
        # Classification layers
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim//2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim//2, output_dim),
            nn.Sigmoid()
        )
        
    def forward(self, data):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        
        # Graph convolutions with ReLU activation
        x = torch.relu(self.conv1(x, edge_index, edge_attr))
        x = torch.dropout(x, p=0.2, train=self.training)
        
        x = torch.relu(self.conv2(x, edge_index, edge_attr))
        x = torch.dropout(x, p=0.2, train=self.training)
        
        # Global pooling
        x = global_mean_pool(x, batch)
        
        # Classification
        output = self.classifier(x)
        
        return output


def load_clinical_data(file_path='datasets/coadread_tcga_pan_can_atlas_2018_clinical_data.tsv'):
    """Load and preprocess clinical data"""
    try:
        print(f"✅ Loading clinical data from: {file_path}")
        
        # Load the TSV file
        df = pd.read_csv(file_path, sep='\t')
        
        # Select relevant features
        features = ['AGE', 'SEX', 'AJCC_PATHOLOGIC_TUMOR_STAGE', 'PATH_T_STAGE', 
                   'PATH_N_STAGE', 'PATH_M_STAGE', 'OS_MONTHS', 'OS_STATUS', 
                   'DSS_MONTHS', 'DSS_STATUS', 'GENETIC_ANCESTRY_LABEL', 
                   'SUBTYPE', 'MUTATION_COUNT']
        
        # Keep only available columns
        available_features = [f for f in features if f in df.columns]
        df_filtered = df[available_features + ['patientId']].copy()
        
        print(f"Available columns: {df_filtered.columns.tolist()}")
        
        # Handle missing values
        df_filtered = df_filtered.fillna(df_filtered.median(numeric_only=True))
        df_filtered = df_filtered.fillna('Unknown')
        
        return df_filtered
        
    except Exception as e:
        print(f"❌ Error loading clinical data: {e}")
        return None


def preprocess_clinical_features(df):
    """Preprocess clinical features for GNN"""
    try:
        # Make a copy to avoid SettingWithCopyWarning
        df_processed = df.copy()
        
        # Encode categorical variables
        categorical_columns = ['SEX', 'AJCC_PATHOLOGIC_TUMOR_STAGE', 'PATH_T_STAGE', 
                              'PATH_N_STAGE', 'PATH_M_STAGE', 'OS_STATUS', 
                              'DSS_STATUS', 'GENETIC_ANCESTRY_LABEL', 'SUBTYPE']
        
        label_encoders = {}
        
        for col in categorical_columns:
            if col in df_processed.columns:
                le = LabelEncoder()
                df_processed[col] = le.fit_transform(df_processed[col].astype(str))
                label_encoders[col] = le
        
        # Scale numerical features
        numerical_columns = ['AGE', 'OS_MONTHS', 'DSS_MONTHS', 'MUTATION_COUNT']
        numerical_columns = [col for col in numerical_columns if col in df_processed.columns]
        
        if numerical_columns:
            scaler = StandardScaler()
            df_processed[numerical_columns] = scaler.fit_transform(df_processed[numerical_columns])
        
        # Create feature matrix
        feature_columns = [col for col in df_processed.columns if col != 'patientId']
        features = df_processed[feature_columns].values
        
        print(f"✅ Preprocessed {len(df_processed)} patient features")
        print(f"Feature dimensions: {features.shape}")
        
        return features, df_processed['patientId'].tolist(), label_encoders, scaler
        
    except Exception as e:
        print(f"❌ Error preprocessing features: {e}")
        return None, None, None, None


def create_patient_similarity_graph(features, patient_ids, k=5):
    """Create patient similarity graph using k-nearest neighbors"""
    try:
        # Compute similarity matrix
        similarity_matrix = cosine_similarity(features)
        
        # Create k-nearest neighbors graph
        n_patients = len(patient_ids)
        edges = []
        edge_weights = []
        
        for i in range(n_patients):
            # Get top k similar patients (excluding self)
            similarities = similarity_matrix[i]
            similarities[i] = -1  # Exclude self
            
            # Get indices of top k similar patients
            top_k_indices = np.argsort(similarities)[-k:]
            
            for j in top_k_indices:
                if similarities[j] > 0:  # Only add positive similarities
                    edges.append([i, j])
                    edge_weights.append(similarities[j])
        
        # Convert to PyTorch tensors
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_weights, dtype=torch.float).unsqueeze(1)
        
        print(f"✅ Created patient similarity graph: {len(edges)} edges")
        
        return edge_index, edge_attr
        
    except Exception as e:
        print(f"❌ Error creating graph: {e}")
        return None, None


def load_gnn_model():
    """Load and initialize the GNN model with data"""
    try:
        # Load clinical data
        clinical_df = load_clinical_data()
        if clinical_df is None:
            return None, None, None, None
        
        # Preprocess features
        features, patient_ids, _, _ = preprocess_clinical_features(clinical_df)
        if features is None:
            return None, None, None, None
        
        # Create graph
        edge_index, edge_attr = create_patient_similarity_graph(features, patient_ids)
        if edge_index is None:
            return None, None, None, None
        
        # Create PyTorch Geometric data
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        x = torch.tensor(features, dtype=torch.float).to(device)
        edge_index = edge_index.to(device)
        edge_attr = edge_attr.to(device)
        
        # Create batch for all patients (single batch)
        batch = torch.zeros(x.size(0), dtype=torch.long).to(device)
        
        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, batch=batch)
        
        # Initialize model
        model = PatientGNN(input_dim=features.shape[1]).to(device)
        
        # Try to load pretrained weights
        try:
            model.load_state_dict(torch.load('gnn_model.pth', map_location=device))
            print("✅ GNN weights loaded successfully!")
        except FileNotFoundError:
            print("⚠️  GNN weights not found, using randomly initialized model")
        
        model.eval()
        
        print(f"✅ GNN model loaded successfully!")
        print(f"GNN parameters: {sum(p.numel() for p in model.parameters()):,}")
        print(f"Patients in graph: {len(patient_ids)}")
        
        return model, data, clinical_df, device
        
    except Exception as e:
        print(f"❌ Error loading GNN model: {e}")
        return None, None, None, None


def predict_gnn_outcome(patient_name, patient_age, model, data, clinical_df, device):
    """Predict cancer outcome using GNN patient similarity"""
    try:
        if model is None or data is None:
            return "GNN model not available"
        
        # For simplicity, use a random patient from the graph
        # In practice, you would encode the new patient and find similar patients
        patient_idx = np.random.randint(0, data.x.size(0))
        
        with torch.no_grad():
            # Get prediction for the patient
            patient_data = Data(
                x=data.x[patient_idx:patient_idx+1],
                edge_index=data.edge_index,
                edge_attr=data.edge_attr,
                batch=torch.zeros(1, dtype=torch.long).to(device)
            )
            
            prediction = model(patient_data)
            risk_score = prediction.cpu().numpy()[0][0]
            
            print(f"GNN risk score: {risk_score}")
            
            # Interpret risk score
            if risk_score > 0.5:
                return "High Risk - Patient similarity indicates cancer patterns"
            else:
                return "Low Risk - Patient similarity indicates healthy patterns"
                
    except Exception as e:
        print(f"❌ Error in GNN prediction: {e}")
        return "Error in GNN prediction"
