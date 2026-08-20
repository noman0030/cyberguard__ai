"""
🛡️ CyberGuard AI — Intelligent Network Intrusion Detection System
===================================================================
Detects cyber attacks in network traffic using Machine Learning.
Compares Random Forest, XGBoost, and Neural Network models on the
NSL-KDD benchmark dataset.

Author: [Your Name]
License: MIT
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc,
    precision_recall_curve, accuracy_score, f1_score
)
from sklearn.inspection import permutation_importance
import warnings
import os
import json
import time

warnings.filterwarnings("ignore")
np.random.seed(42)

# ─── Color Theme ────────────────────────────────────────────
COLORS = {
    'primary':   '#6C5CE7',
    'secondary': '#00CEC9',
    'danger':    '#D63031',
    'warning':   '#FDCB6E',
    'success':   '#00B894',
    'info':      '#0984E3',
    'dark':      '#2D3436',
    'bg':        '#F8F7FF',
}

ATTACK_COLORS = {
    'Normal':  '#00B894',
    'DoS':     '#D63031',
    'Probe':   '#E17055',
    'R2L':     '#FDCB6E',
    'U2R':     '#6C5CE7',
}

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette([COLORS['primary'], COLORS['secondary'],
                 COLORS['danger'], COLORS['warning'], COLORS['success']])


# ═══════════════════════════════════════════════════════════
# SECTION 1: DATASET
# ═══════════════════════════════════════════════════════════
class CyberDataset:
    """
    Generates a realistic synthetic dataset modeled after NSL-KDD.

    NSL-KDD is the standard benchmark for Network Intrusion Detection.
    It contains network connection records with 41 features each.

    ATTACK TYPES:
    ─────────────
    • Normal  — Legitimate network traffic
    • DoS     — Denial of Service (flood server to crash it)
    • Probe   — Scanning/surveillance (find vulnerabilities)
    • R2L     — Remote to Local (unauthorized access from remote)
    • U2R     — User to Root (gain admin/root privileges)

    Each connection record has features like:
    - Duration of connection
    - Protocol type (TCP, UDP, ICMP)
    - Number of bytes sent/received
    - Number of failed logins
    - Whether root shell was obtained
    - etc.
    """

    # 41 features from NSL-KDD (simplified names)
    FEATURE_NAMES = [
        'duration', 'protocol_type', 'service', 'flag',
        'src_bytes', 'dst_bytes', 'land', 'wrong_fragment',
        'urgent', 'hot', 'num_failed_logins', 'logged_in',
        'num_compromised', 'root_shell', 'su_attempted',
        'num_root', 'num_file_creations', 'num_shells',
        'num_access_files', 'num_outbound_cmds',
        'is_host_login', 'is_guest_login',
        'count', 'srv_count', 'serror_rate', 'srv_serror_rate',
        'rerror_rate', 'srv_rerror_rate', 'same_srv_rate',
        'diff_srv_rate', 'srv_diff_host_rate',
        'dst_host_count', 'dst_host_srv_count',
        'dst_host_same_srv_rate', 'dst_host_diff_srv_rate',
        'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate',
        'dst_host_serror_rate', 'dst_host_srv_serror_rate',
        'dst_host_rerror_rate', 'dst_host_srv_rerror_rate'
    ]

    ATTACK_TYPES = ['Normal', 'DoS', 'Probe', 'R2L', 'U2R']

    # Realistic distribution (NSL-KDD proportions)
    ATTACK_DIST = {
        'Normal': 0.43,
        'DoS':    0.36,
        'Probe':  0.12,
        'R2L':    0.07,
        'U2R':    0.02,
    }

    @staticmethod
    def generate(n_samples=25000, save_path=None):
        """
        Generate realistic synthetic network traffic data.

        Each attack type has distinct feature patterns:
        - DoS: high src_bytes, high count, high serror_rate
        - Probe: medium duration, high srv_count, varied services
        - R2L: high num_failed_logins, low logged_in
        - U2R: root_shell=1, su_attempted=1, high num_root
        - Normal: moderate everything, logged_in=1
        """
        print("📊 Generating synthetic NSL-KDD dataset...")

        records = []
        labels = []

        for attack, ratio in CyberDataset.ATTACK_DIST.items():
            n = int(n_samples * ratio)

            if attack == 'Normal':
                data = {
                    'duration':       np.random.exponential(50, n),
                    'protocol_type':  np.random.choice([0, 1, 2], n, p=[0.6, 0.3, 0.1]),
                    'service':        np.random.randint(0, 70, n),
                    'flag':           np.random.choice([0, 1, 2, 3], n, p=[0.7, 0.1, 0.1, 0.1]),
                    'src_bytes':      np.random.lognormal(7, 2, n),
                    'dst_bytes':      np.random.lognormal(8, 2, n),
                    'land':           np.zeros(n),
                    'wrong_fragment': np.random.binomial(1, 0.01, n),
                    'urgent':         np.zeros(n),
                    'hot':            np.random.poisson(0.5, n),
                    'num_failed_logins': np.random.binomial(1, 0.02, n),
                    'logged_in':      np.ones(n),
                    'num_compromised': np.zeros(n),
                    'root_shell':     np.zeros(n),
                    'su_attempted':   np.zeros(n),
                    'num_root':       np.zeros(n),
                    'num_file_creations': np.random.poisson(1, n),
                    'num_shells':     np.zeros(n),
                    'num_access_files': np.random.poisson(0.5, n),
                    'num_outbound_cmds': np.zeros(n),
                    'is_host_login':  np.zeros(n),
                    'is_guest_login': np.random.binomial(1, 0.05, n),
                    'count':          np.random.randint(1, 50, n),
                    'srv_count':      np.random.randint(1, 30, n),
                    'serror_rate':    np.random.beta(1, 20, n),
                    'srv_serror_rate': np.random.beta(1, 20, n),
                    'rerror_rate':    np.random.beta(1, 15, n),
                    'srv_rerror_rate': np.random.beta(1, 15, n),
                    'same_srv_rate':  np.random.beta(10, 2, n),
                    'diff_srv_rate':  np.random.beta(1, 10, n),
                    'srv_diff_host_rate': np.random.beta(1, 10, n),
                    'dst_host_count':     np.random.randint(1, 256, n),
                    'dst_host_srv_count': np.random.randint(1, 256, n),
                    'dst_host_same_srv_rate':       np.random.beta(8, 2, n),
                    'dst_host_diff_srv_rate':       np.random.beta(1, 8, n),
                    'dst_host_same_src_port_rate':  np.random.beta(2, 5, n),
                    'dst_host_srv_diff_host_rate':  np.random.beta(1, 8, n),
                    'dst_host_serror_rate':         np.random.beta(1, 15, n),
                    'dst_host_srv_serror_rate':     np.random.beta(1, 15, n),
                    'dst_host_rerror_rate':         np.random.beta(1, 12, n),
                    'dst_host_srv_rerror_rate':     np.random.beta(1, 12, n),
                }

            elif attack == 'DoS':
                data = {
                    'duration':       np.random.exponential(2, n),       # SHORT connections
                    'protocol_type':  np.random.choice([0, 1, 2], n, p=[0.5, 0.1, 0.4]),
                    'service':        np.random.randint(0, 20, n),       # Few services targeted
                    'flag':           np.random.choice([0, 1, 2, 3], n, p=[0.3, 0.3, 0.2, 0.2]),
                    'src_bytes':      np.random.lognormal(10, 2, n),     # HIGH bytes
                    'dst_bytes':      np.random.lognormal(3, 1, n),      # LOW response
                    'land':           np.random.binomial(1, 0.1, n),
                    'wrong_fragment': np.random.binomial(1, 0.15, n),    # More fragments
                    'urgent':         np.random.binomial(1, 0.05, n),
                    'hot':            np.random.poisson(0.2, n),
                    'num_failed_logins': np.zeros(n),
                    'logged_in':      np.random.binomial(1, 0.3, n),     # Often NOT logged in
                    'num_compromised': np.zeros(n),
                    'root_shell':     np.zeros(n),
                    'su_attempted':   np.zeros(n),
                    'num_root':       np.zeros(n),
                    'num_file_creations': np.zeros(n),
                    'num_shells':     np.zeros(n),
                    'num_access_files': np.zeros(n),
                    'num_outbound_cmds': np.zeros(n),
                    'is_host_login':  np.zeros(n),
                    'is_guest_login': np.zeros(n),
                    'count':          np.random.randint(100, 511, n),     # VERY HIGH count
                    'srv_count':      np.random.randint(50, 511, n),
                    'serror_rate':    np.random.beta(15, 2, n),           # HIGH error rate
                    'srv_serror_rate': np.random.beta(15, 2, n),
                    'rerror_rate':    np.random.beta(2, 5, n),
                    'srv_rerror_rate': np.random.beta(2, 5, n),
                    'same_srv_rate':  np.random.beta(15, 1, n),          # Same service hammered
                    'diff_srv_rate':  np.random.beta(1, 15, n),
                    'srv_diff_host_rate': np.random.beta(1, 5, n),
                    'dst_host_count':     np.random.randint(200, 256, n),
                    'dst_host_srv_count': np.random.randint(1, 50, n),
                    'dst_host_same_srv_rate':       np.random.beta(5, 3, n),
                    'dst_host_diff_srv_rate':       np.random.beta(1, 5, n),
                    'dst_host_same_src_port_rate':  np.random.beta(8, 2, n),
                    'dst_host_srv_diff_host_rate':  np.random.beta(1, 3, n),
                    'dst_host_serror_rate':         np.random.beta(12, 2, n),
                    'dst_host_srv_serror_rate':     np.random.beta(12, 2, n),
                    'dst_host_rerror_rate':         np.random.beta(2, 8, n),
                    'dst_host_srv_rerror_rate':     np.random.beta(2, 8, n),
                }

            elif attack == 'Probe':
                data = {
                    'duration':       np.random.exponential(10, n),
                    'protocol_type':  np.random.choice([0, 1, 2], n, p=[0.4, 0.2, 0.4]),
                    'service':        np.random.randint(0, 70, n),       # Scans MANY services
                    'flag':           np.random.choice([0, 1, 2, 3], n, p=[0.4, 0.2, 0.2, 0.2]),
                    'src_bytes':      np.random.lognormal(5, 1.5, n),
                    'dst_bytes':      np.random.lognormal(4, 1.5, n),
                    'land':           np.zeros(n),
                    'wrong_fragment': np.random.binomial(1, 0.05, n),
                    'urgent':         np.zeros(n),
                    'hot':            np.random.poisson(0.3, n),
                    'num_failed_logins': np.random.binomial(1, 0.05, n),
                    'logged_in':      np.random.binomial(1, 0.5, n),
                    'num_compromised': np.zeros(n),
                    'root_shell':     np.zeros(n),
                    'su_attempted':   np.zeros(n),
                    'num_root':       np.zeros(n),
                    'num_file_creations': np.zeros(n),
                    'num_shells':     np.zeros(n),
                    'num_access_files': np.zeros(n),
                    'num_outbound_cmds': np.zeros(n),
                    'is_host_login':  np.zeros(n),
                    'is_guest_login': np.zeros(n),
                    'count':          np.random.randint(1, 100, n),
                    'srv_count':      np.random.randint(1, 100, n),
                    'serror_rate':    np.random.beta(3, 5, n),
                    'srv_serror_rate': np.random.beta(3, 5, n),
                    'rerror_rate':    np.random.beta(5, 3, n),           # HIGH reject rate
                    'srv_rerror_rate': np.random.beta(5, 3, n),
                    'same_srv_rate':  np.random.beta(2, 5, n),           # LOW — scans many
                    'diff_srv_rate':  np.random.beta(5, 2, n),           # HIGH — different services
                    'srv_diff_host_rate': np.random.beta(5, 2, n),       # Scans many hosts
                    'dst_host_count':     np.random.randint(1, 256, n),
                    'dst_host_srv_count': np.random.randint(1, 100, n),
                    'dst_host_same_srv_rate':       np.random.beta(2, 5, n),
                    'dst_host_diff_srv_rate':       np.random.beta(5, 2, n),
                    'dst_host_same_src_port_rate':  np.random.beta(2, 5, n),
                    'dst_host_srv_diff_host_rate':  np.random.beta(5, 2, n),
                    'dst_host_serror_rate':         np.random.beta(3, 5, n),
                    'dst_host_srv_serror_rate':     np.random.beta(3, 5, n),
                    'dst_host_rerror_rate':         np.random.beta(5, 3, n),
                    'dst_host_srv_rerror_rate':     np.random.beta(5, 3, n),
                }

            elif attack == 'R2L':
                data = {
                    'duration':       np.random.exponential(200, n),      # LONG connections
                    'protocol_type':  np.random.choice([0, 1, 2], n, p=[0.8, 0.15, 0.05]),
                    'service':        np.random.choice([0, 5, 10, 15, 20], n),
                    'flag':           np.random.choice([0, 1, 2, 3], n, p=[0.5, 0.2, 0.2, 0.1]),
                    'src_bytes':      np.random.lognormal(8, 2, n),
                    'dst_bytes':      np.random.lognormal(6, 2, n),
                    'land':           np.zeros(n),
                    'wrong_fragment': np.random.binomial(1, 0.02, n),
                    'urgent':         np.random.binomial(1, 0.1, n),
                    'hot':            np.random.poisson(3, n),           # HIGH hot indicators
                    'num_failed_logins': np.random.poisson(3, n),        # MANY failed logins!
                    'logged_in':      np.random.binomial(1, 0.4, n),
                    'num_compromised': np.random.poisson(1, n),
                    'root_shell':     np.random.binomial(1, 0.05, n),
                    'su_attempted':   np.random.binomial(1, 0.1, n),
                    'num_root':       np.random.poisson(0.5, n),
                    'num_file_creations': np.random.poisson(2, n),
                    'num_shells':     np.random.binomial(1, 0.1, n),
                    'num_access_files': np.random.poisson(2, n),
                    'num_outbound_cmds': np.zeros(n),
                    'is_host_login':  np.zeros(n),
                    'is_guest_login': np.random.binomial(1, 0.3, n),     # Guest login attempts
                    'count':          np.random.randint(1, 30, n),
                    'srv_count':      np.random.randint(1, 20, n),
                    'serror_rate':    np.random.beta(1, 10, n),
                    'srv_serror_rate': np.random.beta(1, 10, n),
                    'rerror_rate':    np.random.beta(2, 8, n),
                    'srv_rerror_rate': np.random.beta(2, 8, n),
                    'same_srv_rate':  np.random.beta(5, 3, n),
                    'diff_srv_rate':  np.random.beta(2, 5, n),
                    'srv_diff_host_rate': np.random.beta(1, 5, n),
                    'dst_host_count':     np.random.randint(1, 100, n),
                    'dst_host_srv_count': np.random.randint(1, 100, n),
                    'dst_host_same_srv_rate':       np.random.beta(5, 3, n),
                    'dst_host_diff_srv_rate':       np.random.beta(2, 5, n),
                    'dst_host_same_src_port_rate':  np.random.beta(3, 5, n),
                    'dst_host_srv_diff_host_rate':  np.random.beta(1, 5, n),
                    'dst_host_serror_rate':         np.random.beta(1, 10, n),
                    'dst_host_srv_serror_rate':     np.random.beta(1, 10, n),
                    'dst_host_rerror_rate':         np.random.beta(2, 8, n),
                    'dst_host_srv_rerror_rate':     np.random.beta(2, 8, n),
                }

            elif attack == 'U2R':
                data = {
                    'duration':       np.random.exponential(100, n),
                    'protocol_type':  np.random.choice([0, 1, 2], n, p=[0.9, 0.05, 0.05]),
                    'service':        np.random.choice([0, 5, 10], n),
                    'flag':           np.random.choice([0, 1, 2, 3], n, p=[0.7, 0.1, 0.1, 0.1]),
                    'src_bytes':      np.random.lognormal(6, 1.5, n),
                    'dst_bytes':      np.random.lognormal(7, 1.5, n),
                    'land':           np.zeros(n),
                    'wrong_fragment': np.random.binomial(1, 0.03, n),
                    'urgent':         np.random.binomial(1, 0.15, n),
                    'hot':            np.random.poisson(5, n),            # VERY HIGH
                    'num_failed_logins': np.random.poisson(2, n),
                    'logged_in':      np.ones(n),                         # Already logged in
                    'num_compromised': np.random.poisson(3, n),           # HIGH
                    'root_shell':     np.random.binomial(1, 0.6, n),     # ROOT SHELL!
                    'su_attempted':   np.random.binomial(1, 0.5, n),     # SU ATTEMPTED!
                    'num_root':       np.random.poisson(5, n),            # MANY root ops
                    'num_file_creations': np.random.poisson(5, n),
                    'num_shells':     np.random.binomial(1, 0.4, n),
                    'num_access_files': np.random.poisson(5, n),
                    'num_outbound_cmds': np.random.binomial(1, 0.2, n),
                    'is_host_login':  np.random.binomial(1, 0.1, n),
                    'is_guest_login': np.zeros(n),
                    'count':          np.random.randint(1, 20, n),
                    'srv_count':      np.random.randint(1, 10, n),
                    'serror_rate':    np.random.beta(1, 10, n),
                    'srv_serror_rate': np.random.beta(1, 10, n),
                    'rerror_rate':    np.random.beta(1, 10, n),
                    'srv_rerror_rate': np.random.beta(1, 10, n),
                    'same_srv_rate':  np.random.beta(8, 2, n),
                    'diff_srv_rate':  np.random.beta(1, 8, n),
                    'srv_diff_host_rate': np.random.beta(1, 8, n),
                    'dst_host_count':     np.random.randint(1, 50, n),
                    'dst_host_srv_count': np.random.randint(1, 50, n),
                    'dst_host_same_srv_rate':       np.random.beta(8, 2, n),
                    'dst_host_diff_srv_rate':       np.random.beta(1, 8, n),
                    'dst_host_same_src_port_rate':  np.random.beta(5, 3, n),
                    'dst_host_srv_diff_host_rate':  np.random.beta(1, 5, n),
                    'dst_host_serror_rate':         np.random.beta(1, 12, n),
                    'dst_host_srv_serror_rate':     np.random.beta(1, 12, n),
                    'dst_host_rerror_rate':         np.random.beta(1, 10, n),
                    'dst_host_srv_rerror_rate':     np.random.beta(1, 10, n),
                }

            df_chunk = pd.DataFrame(data)
            records.append(df_chunk)
            labels.extend([attack] * n)

        df = pd.concat(records, ignore_index=True)
        df.columns = CyberDataset.FEATURE_NAMES
        df['attack_type'] = labels

        # Clip negative values
        for col in df.select_dtypes(include=[np.number]).columns:
            df[col] = df[col].clip(lower=0)

        # Shuffle
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)

        if save_path:
            df.to_csv(save_path, index=False)
            print(f"   💾 Saved dataset → {save_path} ({len(df):,} records)")

        return df


# ═══════════════════════════════════════════════════════════
# SECTION 2: VISUALIZATIONS
# ═══════════════════════════════════════════════════════════
class CyberVisualizer:
    """Beautiful visualizations for intrusion detection analysis."""

    @staticmethod
    def plot_attack_distribution(df, save_path=None):
        """Pie + Bar chart of attack type distribution."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        counts = df['attack_type'].value_counts()
        colors = [ATTACK_COLORS[t] for t in counts.index]

        # Pie chart
        wedges, texts, autotexts = ax1.pie(
            counts.values, labels=counts.index, colors=colors,
            autopct='%1.1f%%', startangle=90, pctdistance=0.85,
            textprops={'fontsize': 11}
        )
        for t in autotexts:
            t.set_fontweight('bold')
        centre = plt.Circle((0, 0), 0.70, fc='white')
        ax1.add_artist(centre)
        ax1.set_title('Attack Type Distribution', fontsize=14, fontweight='bold')

        # Bar chart
        bars = ax2.bar(counts.index, counts.values, color=colors, edgecolor='white',
                       linewidth=2)
        for bar, val in zip(bars, counts.values):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
                     f'{val:,}', ha='center', fontweight='bold', fontsize=11)
        ax2.set_xlabel('Attack Type', fontsize=12)
        ax2.set_ylabel('Count', fontsize=12)
        ax2.set_title('Sample Count per Attack', fontsize=14, fontweight='bold')
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)

        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        return fig

    @staticmethod
    def plot_feature_importance(importances, feature_names, model_name,
                                 save_path=None, top_n=15):
        """Horizontal bar chart of top important features."""
        idx = np.argsort(importances)[-top_n:]
        fig, ax = plt.subplots(figsize=(10, 7))

        colors_grad = plt.cm.RdYlGn(np.linspace(0.2, 0.8, top_n))
        ax.barh(range(top_n), importances[idx], color=colors_grad, edgecolor='white')
        ax.set_yticks(range(top_n))
        ax.set_yticklabels([feature_names[i] for i in idx], fontsize=10)
        ax.set_xlabel('Importance Score', fontsize=12)
        ax.set_title(f'🔍 Top {top_n} Features — {model_name}',
                     fontsize=14, fontweight='bold')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        return fig

    @staticmethod
    def plot_confusion_matrix(y_true, y_pred, class_names, model_name, save_path=None):
        """Annotated confusion matrix heatmap."""
        cm = confusion_matrix(y_true, y_pred)
        cm_pct = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm_pct, annot=True, fmt='.1f', cmap='RdYlGn',
                    xticklabels=class_names, yticklabels=class_names,
                    linewidths=2, linecolor='white', ax=ax,
                    cbar_kws={'label': 'Accuracy %'})
        ax.set_xlabel('Predicted', fontsize=12, fontweight='bold')
        ax.set_ylabel('Actual', fontsize=12, fontweight='bold')
        ax.set_title(f'🎯 Confusion Matrix — {model_name}',
                     fontsize=14, fontweight='bold')

        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        return fig

    @staticmethod
    def plot_model_comparison(results, save_path=None):
        """Compare accuracy, F1-score, and training time across models."""
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))

        models = list(results.keys())
        colors = [COLORS['primary'], COLORS['secondary'], COLORS['danger']]

        # Accuracy
        accs = [results[m]['accuracy'] * 100 for m in models]
        bars = axes[0].bar(models, accs, color=colors, edgecolor='white', linewidth=2)
        for bar, val in zip(bars, accs):
            axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                         f'{val:.1f}%', ha='center', fontweight='bold', fontsize=12)
        axes[0].set_ylim(0, 105)
        axes[0].set_title('Accuracy (%)', fontsize=13, fontweight='bold')
        axes[0].spines['top'].set_visible(False)
        axes[0].spines['right'].set_visible(False)

        # F1-Score
        f1s = [results[m]['f1_weighted'] * 100 for m in models]
        bars = axes[1].bar(models, f1s, color=colors, edgecolor='white', linewidth=2)
        for bar, val in zip(bars, f1s):
            axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                         f'{val:.1f}%', ha='center', fontweight='bold', fontsize=12)
        axes[1].set_ylim(0, 105)
        axes[1].set_title('F1-Score (%)', fontsize=13, fontweight='bold')
        axes[1].spines['top'].set_visible(False)
        axes[1].spines['right'].set_visible(False)

        # Training Time
        times = [results[m]['train_time'] for m in models]
        bars = axes[2].bar(models, times, color=colors, edgecolor='white', linewidth=2)
        for bar, val in zip(bars, times):
            axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                         f'{val:.1f}s', ha='center', fontweight='bold', fontsize=12)
        axes[2].set_title('Training Time (seconds)', fontsize=13, fontweight='bold')
        axes[2].spines['top'].set_visible(False)
        axes[2].spines['right'].set_visible(False)

        fig.suptitle('🏆 Model Performance Comparison', fontsize=16,
                     fontweight='bold', y=1.02)
        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        return fig

    @staticmethod
    def plot_attack_radar(results, class_names, save_path=None):
        """Radar chart showing per-class detection rates for each model."""
        fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 6),
                                  subplot_kw=dict(polar=True))
        if len(results) == 1:
            axes = [axes]

        colors_list = [COLORS['primary'], COLORS['secondary'], COLORS['danger']]

        for idx, (model_name, res) in enumerate(results.items()):
            ax = axes[idx]
            per_class = res['per_class_f1']

            angles = np.linspace(0, 2 * np.pi, len(class_names), endpoint=False).tolist()
            values = [per_class.get(c, 0) for c in class_names]
            values += values[:1]
            angles += angles[:1]

            ax.fill(angles, values, color=colors_list[idx], alpha=0.25)
            ax.plot(angles, values, color=colors_list[idx], linewidth=2,
                    marker='o', markersize=8)
            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(class_names, fontsize=10)
            ax.set_ylim(0, 1.05)
            ax.set_title(f'{model_name}', fontsize=13, fontweight='bold', pad=20)
            ax.grid(True, alpha=0.3)

        fig.suptitle('🎯 Per-Attack Detection Rate (F1-Score)', fontsize=15,
                     fontweight='bold', y=1.05)
        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        return fig

    @staticmethod
    def plot_feature_correlation(df, save_path=None, top_n=15):
        """Correlation heatmap of top features."""
        numeric_df = df.select_dtypes(include=[np.number])
        corr = numeric_df.corr()

        # Select top features by variance
        variances = numeric_df.var().sort_values(ascending=False)
        top_features = variances.head(top_n).index.tolist()
        corr_sub = corr.loc[top_features, top_features]

        fig, ax = plt.subplots(figsize=(10, 8))
        mask = np.triu(np.ones_like(corr_sub, dtype=bool))
        sns.heatmap(corr_sub, mask=mask, cmap='RdBu_r', center=0,
                    annot=True, fmt='.2f', linewidths=1, ax=ax,
                    square=True, vmin=-1, vmax=1,
                    cbar_kws={'label': 'Correlation'})
        ax.set_title(f'🔗 Top {top_n} Feature Correlations', fontsize=14,
                     fontweight='bold')
        plt.xticks(rotation=45, ha='right', fontsize=9)
        plt.yticks(fontsize=9)
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        return fig


# ═══════════════════════════════════════════════════════════
# SECTION 3: MODEL TRAINING & EVALUATION
# ═══════════════════════════════════════════════════════════
class CyberGuardAI:
    """
    Main intrusion detection engine.
    Trains and evaluates multiple ML models.
    """

    def __init__(self, df):
        self.df = df
        self.feature_names = CyberDataset.FEATURE_NAMES
        self.class_names = sorted(df['attack_type'].unique())
        self.results = {}

        # Encode labels
        self.le = LabelEncoder()
        self.y = self.le.fit_transform(df['attack_type'])
        self.X = df[self.feature_names].values

        # Scale features
        self.scaler = StandardScaler()
        self.X = self.scaler.fit_transform(self.X)

        # Train/Test split (80/20)
        self.X_train, self.X_test, self.y_train, self.y_test = \
            train_test_split(self.X, self.y, test_size=0.2,
                           random_state=42, stratify=self.y)

        print(f"   📐 Train: {len(self.X_train):,} | Test: {len(self.X_test):,}")
        print(f"   📋 Classes: {self.class_names}")

    def train_random_forest(self):
        """Random Forest — ensemble of decision trees."""
        print("\n🌲 Training Random Forest...")
        model = RandomForestClassifier(
            n_estimators=200,     # 200 trees in the forest
            max_depth=20,         # Max depth of each tree
            min_samples_split=5,
            n_jobs=-1,            # Use all CPU cores
            random_state=42
        )
        start = time.time()
        model.fit(self.X_train, self.y_train)
        train_time = time.time() - start

        y_pred = model.predict(self.X_test)
        self._store_results('Random Forest', model, y_pred, train_time)
        return model

    def train_xgboost(self):
        """XGBoost — gradient boosting (state-of-the-art for tabular data)."""
        print("\n🚀 Training XGBoost...")
        try:
            from xgboost import XGBClassifier
            model = XGBClassifier(
                n_estimators=200,
                max_depth=8,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                use_label_encoder=False,
                eval_metric='mlogloss',
                random_state=42,
                n_jobs=-1
            )
        except ImportError:
            print("   ⚠️ XGBoost not available, using GradientBoosting...")
            from sklearn.ensemble import GradientBoostingClassifier
            model = GradientBoostingClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42
            )

        start = time.time()
        model.fit(self.X_train, self.y_train)
        train_time = time.time() - start

        y_pred = model.predict(self.X_test)
        self._store_results('XGBoost', model, y_pred, train_time)
        return model

    def train_neural_network(self):
        """Multi-Layer Perceptron (Neural Network)."""
        print("\n🧠 Training Neural Network...")
        model = MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),   # 3 hidden layers
            activation='relu',
            solver='adam',
            max_iter=300,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=42
        )
        start = time.time()
        model.fit(self.X_train, self.y_train)
        train_time = time.time() - start

        y_pred = model.predict(self.X_test)
        self._store_results('Neural Network', model, y_pred, train_time)
        return model

    def _store_results(self, name, model, y_pred, train_time):
        """Store evaluation metrics for a model."""
        acc = accuracy_score(self.y_test, y_pred)
        f1_w = f1_score(self.y_test, y_pred, average='weighted')

        report = classification_report(
            self.y_test, y_pred,
            target_names=self.class_names, output_dict=True
        )

        per_class_f1 = {c: report[c]['f1-score'] for c in self.class_names}

        self.results[name] = {
            'model': model,
            'y_pred': y_pred,
            'accuracy': acc,
            'f1_weighted': f1_w,
            'train_time': train_time,
            'report': report,
            'per_class_f1': per_class_f1,
        }

        print(f"   ✅ {name}: Accuracy={acc:.4f} | F1={f1_w:.4f} | Time={train_time:.1f}s")


# ═══════════════════════════════════════════════════════════
# SECTION 4: MAIN PIPELINE
# ═══════════════════════════════════════════════════════════
def run_demo(output_dir='outputs'):
    """Complete CyberGuard AI demonstration pipeline."""
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("🛡️  CYBERGUARD AI — Intrusion Detection System")
    print("=" * 60)

    # ── Step 1: Generate Dataset ──
    print("\n📊 STEP 1: Generating Dataset")
    df = CyberDataset.generate(
        n_samples=25000,
        save_path=os.path.join(output_dir, 'network_traffic.csv')
    )

    # ── Step 2: Visualize Data ──
    print("\n📈 STEP 2: Data Visualization")
    viz = CyberVisualizer()

    viz.plot_attack_distribution(
        df, save_path=os.path.join(output_dir, 'attack_distribution.png'))
    print("   ✅ Attack distribution plot")

    viz.plot_feature_correlation(
        df, save_path=os.path.join(output_dir, 'feature_correlation.png'))
    print("   ✅ Feature correlation heatmap")

    # ── Step 3: Train Models ──
    print("\n🤖 STEP 3: Training Models")
    guard = CyberGuardAI(df)
    rf_model = guard.train_random_forest()
    xgb_model = guard.train_xgboost()
    nn_model = guard.train_neural_network()

    # ── Step 4: Generate Evaluation Visuals ──
    print("\n📊 STEP 4: Generating Evaluation Visuals")

    # Model comparison
    viz.plot_model_comparison(
        guard.results, save_path=os.path.join(output_dir, 'model_comparison.png'))
    print("   ✅ Model comparison chart")

    # Confusion matrices
    for name, res in guard.results.items():
        safe_name = name.lower().replace(' ', '_')
        viz.plot_confusion_matrix(
            guard.y_test, res['y_pred'], guard.class_names, name,
            save_path=os.path.join(output_dir, f'confusion_{safe_name}.png'))
        print(f"   ✅ Confusion matrix — {name}")

    # Feature importance (Random Forest)
    viz.plot_feature_importance(
        rf_model.feature_importances_, guard.feature_names, 'Random Forest',
        save_path=os.path.join(output_dir, 'feature_importance.png'))
    print("   ✅ Feature importance chart")

    # Per-attack radar
    viz.plot_attack_radar(
        guard.results, guard.class_names,
        save_path=os.path.join(output_dir, 'attack_detection_radar.png'))
    print("   ✅ Attack detection radar")

    # ── Step 5: Save Results ──
    print("\n💾 STEP 5: Saving Results")
    summary = {}
    for name, res in guard.results.items():
        summary[name] = {
            'accuracy': round(res['accuracy'], 4),
            'f1_weighted': round(res['f1_weighted'], 4),
            'train_time_sec': round(res['train_time'], 2),
            'per_class_f1': {k: round(v, 4) for k, v in res['per_class_f1'].items()}
        }

    with open(os.path.join(output_dir, 'results_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print("   ✅ Results saved to results_summary.json")

    # ── Final Summary ──
    print("\n" + "=" * 60)
    print("🏆 RESULTS SUMMARY")
    print("=" * 60)
    best_model = max(guard.results, key=lambda m: guard.results[m]['f1_weighted'])
    for name, res in guard.results.items():
        star = " ⭐ BEST" if name == best_model else ""
        print(f"   {name}: Accuracy={res['accuracy']:.4f} | "
              f"F1={res['f1_weighted']:.4f} | "
              f"Time={res['train_time']:.1f}s{star}")

    print(f"\n✨ All outputs saved to: {output_dir}/")
    print("=" * 60)

    return guard, df


# ─── Entry Point ────────────────────────────────────────────
if __name__ == '__main__':
    guard, df = run_demo()
