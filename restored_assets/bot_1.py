# ==================== IMPORTS ====================
from dotenv import load_dotenv
import os
load_dotenv()

# LangGraph and LLM
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI

# Type hints and utilities
from typing import TypedDict, List, Dict, Any, Annotated, Optional
import operator

# Data Science
import pandas as pd 
import numpy as np
import seaborn as sns 
import matplotlib.pyplot as plt
from scipy import stats

# Scikit-learn - Preprocessing and utilities
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer, KNNImputer

# Scikit-learn - Linear Models (Regression)
from sklearn.linear_model import (
    LinearRegression, Ridge, RidgeCV, 
    Lasso, LassoCV, LassoLars, LassoLarsCV, LassoLarsIC,
    ElasticNet, ElasticNetCV, 
    OrthogonalMatchingPursuit, OrthogonalMatchingPursuitCV,
    BayesianRidge, ARDRegression,
    SGDRegressor, PassiveAggressiveRegressor,
    HuberRegressor, RANSACRegressor, TheilSenRegressor,
    QuantileRegressor, TweedieRegressor, PoissonRegressor, GammaRegressor
)

# Scikit-learn - Ensemble Models (Regression)
from sklearn.ensemble import (
    RandomForestRegressor, ExtraTreesRegressor,
    BaggingRegressor, GradientBoostingRegressor,
    HistGradientBoostingRegressor, AdaBoostRegressor,
    VotingRegressor, StackingRegressor
)

# Scikit-learn - Linear Models (Classification)
from sklearn.linear_model import (
    LogisticRegression, LogisticRegressionCV, RidgeClassifier, RidgeClassifierCV,
    SGDClassifier, Perceptron, PassiveAggressiveClassifier
)

# Scikit-learn - Ensemble Models (Classification)
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier,
    BaggingClassifier, GradientBoostingClassifier,
    HistGradientBoostingClassifier, AdaBoostClassifier,
    VotingClassifier, StackingClassifier
)

# Scikit-learn - SVM
from sklearn.svm import SVC, NuSVC, LinearSVC, SVR, NuSVR, LinearSVR

# Scikit-learn - Neighbors
from sklearn.neighbors import (
    KNeighborsClassifier, RadiusNeighborsClassifier,
    KNeighborsRegressor, RadiusNeighborsRegressor
)

# Scikit-learn - Trees
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, ExtraTreeClassifier, ExtraTreeRegressor

# Scikit-learn - Gaussian Processes
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor

# Scikit-learn - Meta Estimators
from sklearn.multioutput import MultiOutputClassifier, ClassifierChain, MultiOutputRegressor, RegressorChain

# Scikit-learn - Other
from sklearn.cross_decomposition import PLSRegression, PLSCanonical
from sklearn.isotonic import IsotonicRegression
from sklearn.compose import TransformedTargetRegressor

# Warnings
import warnings
warnings.filterwarnings('ignore')








# model 
llm = ChatOpenAI(
    model="gpt-5.4-nano", 
    temperature=0.2  # Lower temperature = more consistent/logical outputs
)

# Call the LLM
response = llm.invoke("What are the most common data cleaning steps for a CSV?")

print(response.content)






# state declaration
class BotState(TypedDict):
    file_path : str
    df :  Any
    data_summery : Dict[str,Any]
    analysis_steps : Annotated[List[str], operator.add]
    insights: Annotated[List[str], operator.add]
    report_content : str





# much needed functions
def load_data_node(state: BotState):
    # 1. Read the data
    df = pd.read_csv(state['file_path'])
    
    # 2. Extract metrics into a Dictionary (as defined in BotState)
    summary_dict = {
        "shape": str(df.shape),
        "columns": list(df.columns),
        "missing_values": df.isnull().sum().to_dict()
    }
    
    # 3. Return the update. LangGraph merges this into the state automatically!
    return {
        "df" : df,
        "data_summery": summary_dict,
        "analysis_steps": ["Loaded dataset and extracted summary"]
    }




def impute_missing_node(state: BotState):
    df = state['df'].copy()
    
    numeric_cols = df.select_dtypes(include=['number']).columns
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns
    
    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())
            
    for col in categorical_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].mode()[0])
            
    return {
        "df": df,
        "insights": ["Automatically filled missing values: Median for numeric, Mode for categorical."],
        "analysis_steps": ["Imputed missing data using column statistics."]
    }







def drop_missing_node(state: BotState):
    df = state['df'].copy()
    total_length = len(df)
    df_cleaned = df.dropna()
    
    return {
        "df": df_cleaned,
        "insights": [f"Dropped {total_length - len(df_cleaned)} rows containing missing values."],
        "analysis_steps": ["Dropped rows with missing values due to low null density."]
    }




    
def check_duplicates_node(state:BotState):

def check_outliers_node(state: BotState):

def encode_categorical_node(state:BotState):

def scale_features_node(state:BotState):

def visualizer(state: BotState):








def base_regression_node(state: BotState):
    models = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(),
        "RidgeCV": RidgeCV(),
        "Lasso": Lasso(),
        "LassoCV": LassoCV(),
        "LassoLars": LassoLars(),
        "LassoLarsCV": LassoLarsCV(),
        "LassoLarsIC": LassoLarsIC(),
        "ElasticNet": ElasticNet(),
        "ElasticNetCV": ElasticNetCV(),
        "OrthogonalMatchingPursuit": OrthogonalMatchingPursuit(),
        "OrthogonalMatchingPursuitCV": OrthogonalMatchingPursuitCV(),
        "BayesianRidge": BayesianRidge(),
        "ARDRegression": ARDRegression(),
        "StochasticGradientDescentRegressor": StochasticGradientDescentRegressor(),
        "PassiveAggressiveRegressor": PassiveAggressiveRegressor(),
        "HuberRegressor": HuberRegressor(),
        "RANSACRegressor": RANSACRegressor(),
        "TheilSenRegressor": TheilSenRegressor(),
        "QuantileRegressor": QuantileRegressor(),
        "TweedieRegressor": TweedieRegressor(),
        "PoissonRegressor": PoissonRegressor(),
        "GammaRegressor": GammaRegressor()
    }
    

def ensemble_node(state: BotState):
    models = {
        "RandomForest": RandomForestRegressor(),
        "ExtraTrees": ExtraTreesRegressor(),
        "Bagging": BaggingRegressor(),
        "GradientBoosting": GradientBoostingRegressor(),
        "HistGradientBoosting": HistGradientBoostingRegressor(),
        "AdaBoost": AdaBoostRegressor(),
        "Voting": VotingRegressor(estimators=[]),
        "Stacking": StackingRegressor(estimators=[])
    }

def svm_node(state: BotState):
    models = {
        "SVR": SVR(),
        "NuSVR": NuSVR(),
        "LinearSVR": LinearSVR()
    }

def neighbors_node(state: BotState):
    models = {
        "KNeighborsRegressor": KNeighborsRegressor(),
        "RadiusNeighborsRegressor": RadiusNeighborsRegressor()
    }

def tree_node(state: BotState):
    models = {
        "DecisionTreeRegressor": DecisionTreeRegressor(),
        "ExtraTreeRegressor": ExtraTreeRegressor()
    }

def gaussian_node(state: BotState):
    models = {
        "GaussianProcessRegressor": GaussianProcessRegressor()
    }

def cross_decomposition_node(state: BotState):
    models = {
        "PLSRegression": PLSRegression(),
        "PLSCanonical": PLSCanonical()
    }

def special_regressors_node(state: BotState):
    models = {
        "IsotonicRegression": IsotonicRegression(),
        "TransformedTargetRegressor": TransformedTargetRegressor()
    }

def meta_estimators_node(state: BotState):
    models = {
        "MultiOutputRegressor": MultiOutputRegressor(estimator=None),
        "RegressorChain": RegressorChain(base_estimator=None)
    }

def ensemble_classification_node(state: BotState):
    models = {
        "RandomForestClassifier": RandomForestClassifier(),
        "ExtraTreesClassifier": ExtraTreesClassifier(),
        "BaggingClassifier": BaggingClassifier(),
        "GradientBoostingClassifier": GradientBoostingClassifier(),
        "HistGradientBoostingClassifier": HistGradientBoostingClassifier(),
        "AdaBoostClassifier": AdaBoostClassifier(),
        "VotingClassifier": VotingClassifier(estimators=[]),
        "StackingClassifier": StackingClassifier(estimators=[])
    }

def linear_classification_node(state: BotState):
    models = {
        "LogisticRegression": LogisticRegression(),
        "LogisticRegressionCV": LogisticRegressionCV(),
        "RidgeClassifier": RidgeClassifier(),
        "RidgeClassifierCV": RidgeClassifierCV(),
        "SGDClassifier": SGDClassifier(),
        "Perceptron": Perceptron(),
        "PassiveAggressiveClassifier": PassiveAggressiveClassifier()
    }

def svm_classification_node(state: BotState):
    models = {
        "SVC": SVC(),
        "NuSVC": NuSVC(),
        "LinearSVC": LinearSVC()
    }

def neighbors_classification_node(state: BotState):
    models = {
        "KNeighborsClassifier": KNeighborsClassifier(),
        "RadiusNeighborsClassifier": RadiusNeighborsClassifier()
    }

def tree_classification_node(state: BotState):
    models = {
        "DecisionTreeClassifier": DecisionTreeClassifier(),
        "ExtraTreeClassifier": ExtraTreeClassifier()
    }

def gaussian_classification_node(state: BotState):
    models = {
        "GaussianProcessClassifier": GaussianProcessClassifier()
    }

def meta_estimators_classification_node(state: BotState):
    models = {
        "MultiOutputClassifier": MultiOutputClassifier(estimator=None),
        "ClassifierChain": ClassifierChain(base_estimator=None)
    }

def svm_regression_node(state: BotState):
    models = {
        "SVR": SVR(),
        "NuSVR": NuSVR(),
        "LinearSVR": LinearSVR()
    }








def dl_classification_node(state: BotState):

def dl_classification_node(state: BotState):











def report_generator(state: BotState):
    state_history = app.get_state_history(config)

for version in state_history:
    print(f"Node that caused change: {version.next}")
    print(f"State space at this exact moment: {version.values}")
    print("-" * 40)

