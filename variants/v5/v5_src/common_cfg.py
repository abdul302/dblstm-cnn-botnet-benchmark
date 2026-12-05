
import os, re, io, glob, json, time, math, random, shutil, warnings, urllib.request
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score,
                             matthews_corrcoef, roc_auc_score, average_precision_score, confusion_matrix)
from scipy.stats import friedmanchisquare, wilcoxon, binomtest

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# SHARED SETTINGS (same in every dataset script; change only if you change all three)
# ----------------------------------------------------------------------------
RUN_GROUPS = ["main"]          # "main" = proposed + all baselines | "ablation" = 5 ablations of the
                               # proposed model | "context" = no-host-context ablation. Run "main" first,
                               # then e.g. ["ablation", "context"] with RESUME_FROM = the main output.
RUN_PART = "all"               # "all" | "deep" (GPU session) | "trees" (CPU session: no GPU quota used)
RUN_ONLY = []                  # e.g. ["DBLSTM-CNN-v5"] to run a subset; [] = everything in RUN_GROUPS
USE_XGBOOST = True             # reviewers expect a boosted-tree baseline; keep it for a fair paper
RESUME_FROM = []               # earlier output folders to merge, e.g. ["/kaggle/input/<notebook-output>/<dataset>_v5"]
FORCE_RERUN = []               # model names to delete and run again
SMOKE_TEST = False             # True = tiny synthetic data, checks the code end to end in minutes

PROPOSED = "DBLSTM-CNN-v5"
CONTEXT_MODELS = [PROPOSED, "BiLSTM", "XGBoost"]
SEED = 42
SEEDS = [42, 43, 44]           # first seed tunes; the others reuse its configs (only the training seed changes)
SEQ_LEN = 10                   # flows per host window
IMBALANCE = "weights"          # class-weighted loss for every model (no SMOTE)
DEDUP_TRAIN = True             # drop duplicate / conflicting TRAINING rows only
N_TRIALS = 6                   # random-search trials (+ the default config) - SAME for every model
TUNE_ROWS = 150_000
TREE_TUNE_ROWS = 60_000
TUNE_EPOCHS = 8
BATCH_SIZE = 1024
MAX_EPOCHS = 40
PATIENCE = 8                   # epochs without validation PR-AUC improvement
WARMUP_EPOCHS = 2              # linear warm-up, then cosine decay
MIN_LR_FRAC = 0.05
GRAD_CLIP = 1.0
CONVERGE_TOL = 0.002
MAX_RESTARTS = 2               # only for real divergence (NaN / inf)
USE_AMP = True
VERBOSE_EPOCHS = False
BOOTSTRAP = 500                # paired bootstrap resamples for design-B confidence intervals
