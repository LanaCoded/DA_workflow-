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


# ==================== INITIALIZE LLM ====================
def initialize_llm(model: str = "gpt-4o-mini", temperature: float = 0.2) -> ChatOpenAI:
    """Initialize the LLM with configuration."""
    try:
        return ChatOpenAI(model=model, temperature=temperature)
    except Exception as e:
        print(f"❌ Error initializing LLM: {e}")
        raise


# ==================== STATE DEFINITION ====================
class BotState(TypedDict):
    """State TypedDict for data analysis workflow."""
    file_path: str
    df: Optional[pd.DataFrame]
    data_summary: Dict[str, Any]
    analysis_steps: Annotated[List[str], operator.add]
    insights: Annotated[List[str], operator.add]
    outliers_info: Dict[str, Any]
    duplicates_info: Dict[str, int]
    categorical_columns: List[str]
    numeric_columns: List[str]
    report_content: str


# ==================== NODE FUNCTIONS ====================

def load_data_node(state: BotState) -> Dict[str, Any]:
    """Load data from CSV and extract summary statistics."""
    try:
        # Read the CSV file
        df = pd.read_csv(state['file_path'])
        
        # Separate numeric and categorical columns
        numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # Extract comprehensive metrics
        summary_dict = {
            "shape": df.shape,
            "columns": list(df.columns),
            "dtypes": df.dtypes.to_dict(),
            "missing_values": df.isnull().sum().to_dict(),
            "missing_percentage": (df.isnull().sum() / len(df) * 100).round(2).to_dict(),
            "numeric_columns": numeric_cols,
            "categorical_columns": categorical_cols,
        }
        
        return {
            "df": df,
            "data_summary": summary_dict,
            "categorical_columns": categorical_cols,
            "numeric_columns": numeric_cols,
            "analysis_steps": ["✅ Loaded dataset and extracted summary"],
        }
    except FileNotFoundError:
        raise ValueError(f"❌ File not found: {state['file_path']}")
    except Exception as e:
        raise Exception(f"❌ Error loading data: {str(e)}")


def impute_missing_node(state: BotState) -> Dict[str, Any]:
    """Impute missing values using appropriate strategies."""
    try:
        if state['df'] is None:
            return {"insights": ["⚠️ No data to impute"]}
        
        df = state['df'].copy()
        imputation_summary = {}
        
        numeric_cols = state.get('numeric_columns', df.select_dtypes(include=['number']).columns.tolist())
        categorical_cols = state.get('categorical_columns', df.select_dtypes(include=['object', 'category']).columns.tolist())
        
        # Impute numeric columns with median
        for col in numeric_cols:
            missing_count = df[col].isnull().sum()
            if missing_count > 0:
                df[col].fillna(df[col].median(), inplace=True)
                imputation_summary[col] = f"Filled {missing_count} missing values with median"
        
        # Impute categorical columns with mode
        for col in categorical_cols:
            missing_count = df[col].isnull().sum()
            if missing_count > 0:
                mode_value = df[col].mode()[0] if len(df[col].mode()) > 0 else "Unknown"
                df[col].fillna(mode_value, inplace=True)
                imputation_summary[col] = f"Filled {missing_count} missing values with mode"
        
        return {
            "df": df,
            "insights": [f"✅ Imputed missing values: {imputation_summary}"],
            "analysis_steps": ["Imputed missing data using column statistics (median/mode)"]
        }
    except Exception as e:
        raise Exception(f"❌ Error imputing missing values: {str(e)}")


def drop_missing_node(state: BotState) -> Dict[str, Any]:
    """Drop rows with missing values."""
    try:
        if state['df'] is None:
            return {"insights": ["⚠️ No data to process"]}
        
        df = state['df'].copy()
        initial_rows = len(df)
        df_cleaned = df.dropna() if df[state.get('numeric_columns', []) + state.get('categorical_columns', [])].isnull().any(axis=1).sum() > 0.3 * len(df) 
        dropped_rows = initial_rows - len(df_cleaned)
        
        return {
            "df": df_cleaned,
            "insights": [f"✅ Dropped {dropped_rows} rows containing missing values"],
            "analysis_steps": ["Dropped rows with missing values"]
        }
    except Exception as e:
        raise Exception(f"❌ Error dropping missing values: {str(e)}")


def check_duplicates_node(state: BotState) -> Dict[str, Any]:
    """Check and remove duplicate rows."""
    try:
        if state['df'] is None:
            return {"insights": ["⚠️ No data to check for duplicates"]}
        
        df = state['df'].copy()
        duplicate_count = df.duplicated().sum()
        
        if duplicate_count > 0:
            df_cleaned = df.drop_duplicates()
            return {
                "df": df_cleaned,
                "duplicates_info": {"found": duplicate_count, "removed": duplicate_count},
                "insights": [f"✅ Found and removed {duplicate_count} duplicate rows"],
                "analysis_steps": ["Checked and removed duplicate rows"]
            }
        else:
            return {
                "duplicates_info": {"found": 0, "removed": 0},
                "insights": ["✅ No duplicate rows found"],
                "analysis_steps": ["Checked for duplicates: none found"]
            }
    except Exception as e:
        raise Exception(f"❌ Error checking duplicates: {str(e)}")


def check_outliers_node(state: BotState) -> Dict[str, Any]:
    """Detect outliers using IQR method."""
    try:
        if state['df'] is None:
            return {"insights": ["⚠️ No data to check for outliers"]}
        
        df = state['df'].copy()
        numeric_cols = state.get('numeric_columns', df.select_dtypes(include=['number']).columns.tolist())
        
        outliers_info = {}
        total_outliers = 0
        
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outlier_count = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
            if outlier_count > 0:
                outliers_info[col] = {
                    "count": int(outlier_count),
                    "bounds": (float(lower_bound), float(upper_bound))
                }
                total_outliers += outlier_count
        
        return {
            "outliers_info": outliers_info,
            "insights": [f"✅ Detected {total_outliers} potential outliers using IQR method"],
            "analysis_steps": ["Checked for outliers using Interquartile Range method"]
        }
    except Exception as e:
        raise Exception(f"❌ Error checking outliers: {str(e)}")


def encode_categorical_node(state: BotState) -> Dict[str, Any]:
    """Encode categorical variables."""
    try:
        if state['df'] is None:
            return {"insights": ["⚠️ No data to encode"]}
        
        df = state['df'].copy()
        categorical_cols = state.get('categorical_columns', df.select_dtypes(include=['object', 'category']).columns.tolist())
        
        encoding_info = {}
        
        if len(categorical_cols) == 0:
            return {
                "df": df,
                "insights": ["✅ No categorical columns to encode"],
                "analysis_steps": ["Checked for categorical encoding: none needed"]
            }
        
        # Use LabelEncoder for ordinal encoding
        label_encoders = {}
        for col in categorical_cols:
            le = LabelEncoder()
            df[f"{col}_encoded"] = le.fit_transform(df[col].astype(str))
            label_encoders[col] = le
            encoding_info[col] = {
                "classes": le.classes_.tolist(),
                "encoding_type": "label_encoding"
            }
        
        return {
            "df": df,
            "insights": [f"✅ Encoded {len(categorical_cols)} categorical columns"],
            "analysis_steps": ["Encoded categorical variables using Label Encoding"]
        }
    except Exception as e:
        raise Exception(f"❌ Error encoding categorical variables: {str(e)}")


def scale_features_node(state: BotState) -> Dict[str, Any]:
    """Scale numeric features using StandardScaler."""
    try:
        if state['df'] is None:
            return {"insights": ["⚠️ No data to scale"]}
        
        df = state['df'].copy()
        numeric_cols = state.get('numeric_columns', df.select_dtypes(include=['number']).columns.tolist())
        
        if len(numeric_cols) == 0:
            return {
                "df": df,
                "insights": ["✅ No numeric columns to scale"],
                "analysis_steps": ["Checked for feature scaling: none needed"]
            }
        
        scaler = StandardScaler()
        df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
        
        return {
            "df": df,
            "insights": [f"✅ Scaled {len(numeric_cols)} numeric features using StandardScaler"],
            "analysis_steps": ["Scaled numeric features to mean=0, std=1"]
        }
    except Exception as e:
        raise Exception(f"❌ Error scaling features: {str(e)}")


def visualizer(state: BotState) -> Dict[str, Any]:
    """Create visualizations of the data."""
    try:
        if state['df'] is None:
            return {"insights": ["⚠️ No data to visualize"]}
        
        df = state['df'].copy()
        numeric_cols = state.get('numeric_columns', df.select_dtypes(include=['number']).columns.tolist())
        
        # Create visualizations
        fig, axes = plt.subplots(1, min(2, len(numeric_cols)), figsize=(12, 4))
        
        if len(numeric_cols) > 0:
            for idx, col in enumerate(numeric_cols[:2]):
                if len(numeric_cols) == 1:
                    ax = axes
                else:
                    ax = axes[idx]
                df[col].hist(ax=ax, bins=30, edgecolor='black')
                ax.set_title(f"Distribution of {col}")
                ax.set_xlabel(col)
                ax.set_ylabel("Frequency")
        
        plt.tight_layout()
        plt.savefig("data_visualization.png", dpi=100)
        plt.close()
        
        return {
            "insights": ["✅ Created visualizations and saved to 'data_visualization.png'"],
            "analysis_steps": ["Generated distribution plots for numeric features"]
        }
    except Exception as e:
        raise Exception(f"❌ Error creating visualizations: {str(e)}")


def generate_report_node(state: BotState) -> Dict[str, Any]:
    """Generate a comprehensive analysis report."""
    try:
        report = "="*60 + "\n"
        report += "📊 DATA ANALYSIS REPORT\n"
        report += "="*60 + "\n\n"
        
        # Summary
        if state.get('data_summary'):
            summary = state['data_summary']
            report += "📈 DATASET SUMMARY\n"
            report += f"Shape: {summary.get('shape', 'N/A')}\n"
            report += f"Columns: {summary.get('columns', 'N/A')}\n\n"
        
        # Insights
        if state.get('insights'):
            report += "💡 INSIGHTS\n"
            for insight in state['insights']:
                report += f"• {insight}\n"
            report += "\n"
        
        # Analysis steps
        if state.get('analysis_steps'):
            report += "📋 ANALYSIS STEPS COMPLETED\n"
            for step in state['analysis_steps']:
                report += f"• {step}\n"
        
        report += "\n" + "="*60 + "\n"
        
        return {
            "report_content": report,
            "insights": ["✅ Generated comprehensive analysis report"]
        }
    except Exception as e:
        raise Exception(f"❌ Error generating report: {str(e)}")
    






# ==================== MAIN EXECUTION ====================

def build_analysis_graph():
    """Build and return the LangGraph workflow."""
    graph_builder = StateGraph(BotState)
    
    # Add nodes
    graph_builder.add_node("load_data", load_data_node)
    graph_builder.add_node("impute_missing", impute_missing_node)
    graph_builder.add_node("drop_missing", drop_missing_node)
    graph_builder.add_node("check_duplicates", check_duplicates_node)
    graph_builder.add_node("check_outliers", check_outliers_node)
    graph_builder.add_node("encode_categorical", encode_categorical_node)
    graph_builder.add_node("scale_features", scale_features_node)
    graph_builder.add_node("visualize", visualizer)
    graph_builder.add_node("generate_report", generate_report_node)
    
    # Add edges
    graph_builder.add_edge(START, "load_data")
    graph_builder.add_edge("load_data", "check_duplicates")
    graph_builder.add_edge("check_duplicates", "check_outliers")
    graph_builder.add_edge("check_outliers", "impute_missing")
    graph_builder.add_edge("impute_missing", "encode_categorical")
    graph_builder.add_edge("encode_categorical", "scale_features")
    graph_builder.add_edge("scale_features", "visualize")
    graph_builder.add_edge("visualize", "generate_report")
    graph_builder.add_edge("generate_report", END)
    
    return graph_builder.compile()


def run_analysis(file_path: str):
    """Run the complete data analysis workflow."""
    try:
        print("\n🚀 Starting Data Analysis Pipeline...\n")
        
        # Build the graph
        graph = build_analysis_graph()
        
        # Initialize state
        initial_state = {
            "file_path": file_path,
            "df": None,
            "data_summary": {},
            "analysis_steps": [],
            "insights": [],
            "outliers_info": {},
            "duplicates_info": {},
            "categorical_columns": [],
            "numeric_columns": [],
            "report_content": ""
        }
        
        # Run the workflow
        result = graph.invoke(initial_state)
        
        # Print report
        print(result.get('report_content', 'No report generated'))
        
        return result
    
    except Exception as e:
        print(f"❌ Pipeline failed: {str(e)}")
        raise


if __name__ == "__main__":
    # Example usage
    # Uncomment and replace with your CSV file path
    # result = run_analysis("your_data.csv")
    
    print("✅ Data Analysis Pipeline Module Loaded Successfully!")
    print("Use: run_analysis('path_to_your_csv.csv') to start analysis")
