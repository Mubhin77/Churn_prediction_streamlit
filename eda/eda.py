import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Customer Churn EDA Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {padding: 2rem;}
    .stMetric {
        background-color: #f0f2f6; 
        padding: 1rem; 
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    h1 {color: #1f77b4; text-align: center;}
    h2 {color: #2c3e50; margin-top: 2rem;}
    h3 {color: #34495e;}
    .insight-box {
        padding: 15px;
        border-radius: 8px;
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
        margin: 10px 0;
    }
    </style>
""", unsafe_allow_html=True)

# Load and prepare data
@st.cache_data
def load_data():
    """Load the churn dataset"""
    try:
        # Try to load from your data directory
        df = pd.read_csv('../data/churn.csv')
    except FileNotFoundError:
        st.error("Could not find '../data/churn.csv'. Please check the file path.")
        st.stop()
    
    # Clean the data
    if 'TotalCharges' in df.columns:
        # Handle cases where TotalCharges might be empty strings or non-numeric
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        df = df.dropna(subset=['TotalCharges'])
    
    # Standardize column names if needed
    
    # Ensure Churn is in Yes/No format
    if df['Churn'].dtype != 'object':
        df['Churn'] = df['Churn'].map({1: 'Yes', 0: 'No'})
    
    return df

# Load data
df = load_data()

# Title and intro
st.title("📊 Customer Churn Analysis Dashboard")
st.markdown("### Exploratory Data Analysis with Interactive Visualizations")
st.markdown("---")

# Sidebar navigation
st.sidebar.title("Navigation")
st.sidebar.markdown("Explore different aspects of customer churn")

pages = [
    "🏠 Overview",
    "👥 Demographics",
    "💼 Services & Contract",
    "💰 Financial Analysis",
    "⏱️ Tenure Analysis",
    "🔍 Correlation Insights"
]

selected_page = st.sidebar.radio("Select Analysis:", pages)

# Color palette
COLORS = {
    'churn': ['#2ecc71', '#e74c3c'],
    'palette': 'Set2'
}

# ==================== OVERVIEW PAGE ====================
if selected_page == "🏠 Overview":
    st.header("📈 Dataset Overview")
    
    # Key Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    total_customers = len(df)
    churned = len(df[df['Churn'] == 'Yes'])
    retained = len(df[df['Churn'] == 'No'])
    churn_rate = (churned / total_customers) * 100
    
    with col1:
        st.metric("Total Customers", f"{total_customers:,}")
    with col2:
        st.metric("Churned Customers", f"{churned:,}", delta=f"-{churn_rate:.1f}%", delta_color="inverse")
    with col3:
        st.metric("Retained Customers", f"{retained:,}", delta=f"{100-churn_rate:.1f}%")
    with col4:
        st.metric("Churn Rate", f"{churn_rate:.1f}%")
    
    st.markdown("---")
    
    # Visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Churn Distribution")
        fig, ax = plt.subplots(figsize=(8, 6))
        churn_counts = df['Churn'].value_counts()
        bars = ax.bar(churn_counts.index, churn_counts.values, color=COLORS['churn'], edgecolor='black', linewidth=1.5)
        ax.set_xlabel('Churn Status', fontsize=12, fontweight='bold')
        ax.set_ylabel('Number of Customers', fontsize=12, fontweight='bold')
        ax.set_title('Customer Churn Distribution', fontsize=14, fontweight='bold')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}\n({height/total_customers*100:.1f}%)',
                   ha='center', va='bottom', fontweight='bold')
        
        st.pyplot(fig)
        plt.close()
    
    with col2:
        st.subheader("Churn Pie Chart")
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.pie(churn_counts.values, labels=churn_counts.index, autopct='%1.1f%%',
               colors=COLORS['churn'], startangle=90, textprops={'fontsize': 12, 'fontweight': 'bold'})
        ax.set_title('Churn Proportion', fontsize=14, fontweight='bold')
        st.pyplot(fig)
        plt.close()
    
    # Insights
    st.markdown("---")
    st.markdown("### 💡 Key Insights")
    st.markdown(f"""
    <div class="insight-box">
    <strong>📊 Churn Overview:</strong><br>
    • Out of <strong>{total_customers:,}</strong> customers, <strong>{churned}</strong> have churned ({churn_rate:.1f}%)<br>
    • The retention rate stands at <strong>{100-churn_rate:.1f}%</strong><br>
    • This indicates {'a healthy retention rate' if churn_rate < 20 else 'room for improvement in retention strategies'}
    </div>
    """, unsafe_allow_html=True)
    
    # Sample data
    st.markdown("---")
    st.subheader("📋 Sample Data Preview")
    st.dataframe(df.head(10),width='stretch')
    
    # Dataset info
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Columns", len(df.columns))
    with col2:
        st.metric("Total Rows", len(df))
    with col3:
        st.metric("Missing Values", df.isnull().sum().sum())

# ==================== DEMOGRAPHICS PAGE ====================
elif selected_page == "👥 Demographics":
    st.header("👥 Customer Demographics Analysis")
    
    col1, col2 = st.columns(2)
    
    # Gender Analysis
    if 'gender' in df.columns:
        with col1:
            st.subheader("Gender vs Churn")
            fig, ax = plt.subplots(figsize=(8, 6))
            gender_churn = pd.crosstab(df['gender'], df['Churn'])
            gender_churn.plot(kind='bar', ax=ax, color=COLORS['churn'], edgecolor='black')
            ax.set_xlabel('Gender', fontsize=12, fontweight='bold')
            ax.set_ylabel('Number of Customers', fontsize=12, fontweight='bold')
            ax.set_title('Gender Distribution by Churn Status', fontsize=14, fontweight='bold')
            ax.legend(title='Churn', labels=['No', 'Yes'])
            plt.xticks(rotation=0)
            st.pyplot(fig)
            plt.close()
    
    # Senior Citizen Analysis
    if 'SeniorCitizen' in df.columns:
        with col2:
            st.subheader("Senior Citizen vs Churn")
            fig, ax = plt.subplots(figsize=(8, 6))
            senior_churn = pd.crosstab(df['SeniorCitizen'], df['Churn'])
            senior_churn.plot(kind='bar', ax=ax, color=COLORS['churn'], edgecolor='black')
            ax.set_xlabel('Senior Citizen (0=No, 1=Yes)', fontsize=12, fontweight='bold')
            ax.set_ylabel('Number of Customers', fontsize=12, fontweight='bold')
            ax.set_title('Senior Citizen Status by Churn', fontsize=14, fontweight='bold')
            ax.legend(title='Churn', labels=['No', 'Yes'])
            plt.xticks(rotation=0)
            st.pyplot(fig)
            plt.close()
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    # Partner Analysis
    if 'Partner' in df.columns:
        with col1:
            st.subheader("Partner Status vs Churn")
            fig, ax = plt.subplots(figsize=(8, 6))
            partner_churn = pd.crosstab(df['Partner'], df['Churn'], normalize='index') * 100
            partner_churn.plot(kind='bar', ax=ax, color=COLORS['churn'], edgecolor='black')
            ax.set_xlabel('Has Partner', fontsize=12, fontweight='bold')
            ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
            ax.set_title('Churn Rate by Partner Status', fontsize=14, fontweight='bold')
            ax.legend(title='Churn', labels=['No', 'Yes'])
            plt.xticks(rotation=0)
            st.pyplot(fig)
            plt.close()
    
    # Dependents Analysis
    if 'Dependents' in df.columns:
        with col2:
            st.subheader("Dependents vs Churn")
            fig, ax = plt.subplots(figsize=(8, 6))
            dependents_churn = pd.crosstab(df['Dependents'], df['Churn'], normalize='index') * 100
            dependents_churn.plot(kind='bar', ax=ax, color=COLORS['churn'], edgecolor='black')
            ax.set_xlabel('Has Dependents', fontsize=12, fontweight='bold')
            ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
            ax.set_title('Churn Rate by Dependents Status', fontsize=14, fontweight='bold')
            ax.legend(title='Churn', labels=['No', 'Yes'])
            plt.xticks(rotation=0)
            st.pyplot(fig)
            plt.close()
    
    # Insights
    st.markdown("---")
    st.markdown("### 💡 Key Insights")
    
    insights = []
    
    if 'gender' in df.columns:
        gender_churn_rate = df.groupby('gender')['Churn'].apply(lambda x: (x == 'Yes').sum() / len(x) * 100)
        male_rate = gender_churn_rate.get('Male', 0)
        female_rate = gender_churn_rate.get('Female', 0)
        insights.append(f"• Gender: Male churn rate: <strong>{male_rate:.1f}%</strong>, Female: <strong>{female_rate:.1f}%</strong>")
    
    if 'SeniorCitizen' in df.columns:
        senior_churn_rate = df.groupby('SeniorCitizen')['Churn'].apply(lambda x: (x == 'Yes').sum() / len(x) * 100)
        insights.append(f"• Senior citizens have a churn rate of <strong>{senior_churn_rate.get(1, 0):.1f}%</strong> vs non-seniors at <strong>{senior_churn_rate.get(0, 0):.1f}%</strong>")
    
    insights.append("• Customers with partners and dependents tend to have lower churn rates")
    insights.append("• Family-oriented customers show higher loyalty")
    
    st.markdown(f"""
    <div class="insight-box">
    <strong>👥 Demographic Patterns:</strong><br>
    {'<br>'.join(insights)}
    </div>
    """, unsafe_allow_html=True)

# ==================== SERVICES & CONTRACT PAGE ====================
elif selected_page == "💼 Services & Contract":
    st.header("💼 Services & Contract Analysis")
    
    col1, col2 = st.columns(2)
    
    # Contract Type
    if 'Contract' in df.columns:
        with col1:
            st.subheader("Contract Type vs Churn")
            fig, ax = plt.subplots(figsize=(8, 6))
            contract_churn = pd.crosstab(df['Contract'], df['Churn'])
            contract_churn.plot(kind='bar', ax=ax, color=COLORS['churn'], edgecolor='black')
            ax.set_xlabel('Contract Type', fontsize=12, fontweight='bold')
            ax.set_ylabel('Number of Customers', fontsize=12, fontweight='bold')
            ax.set_title('Contract Type Distribution by Churn', fontsize=14, fontweight='bold')
            ax.legend(title='Churn', labels=['No', 'Yes'])
            plt.xticks(rotation=15)
            st.pyplot(fig)
            plt.close()
    
    # Internet Service
    if 'InternetService' in df.columns:
        with col2:
            st.subheader("Internet Service vs Churn")
            fig, ax = plt.subplots(figsize=(8, 6))
            internet_churn = pd.crosstab(df['InternetService'], df['Churn'])
            internet_churn.plot(kind='bar', ax=ax, color=COLORS['churn'], edgecolor='black')
            ax.set_xlabel('Internet Service Type', fontsize=12, fontweight='bold')
            ax.set_ylabel('Number of Customers', fontsize=12, fontweight='bold')
            ax.set_title('Internet Service by Churn Status', fontsize=14, fontweight='bold')
            ax.legend(title='Churn', labels=['No', 'Yes'])
            plt.xticks(rotation=15)
            st.pyplot(fig)
            plt.close()
    
    st.markdown("---")
    
    # Contract churn rate comparison
    if 'Contract' in df.columns:
        st.subheader("Churn Rate by Contract Type")
        contract_churn_rate = df.groupby('Contract')['Churn'].apply(lambda x: (x == 'Yes').sum() / len(x) * 100).sort_values(ascending=False)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.barh(contract_churn_rate.index, contract_churn_rate.values, color=['#e74c3c', '#f39c12', '#27ae60'])
        ax.set_xlabel('Churn Rate (%)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Contract Type', fontsize=12, fontweight='bold')
        ax.set_title('Churn Rate Comparison by Contract Type', fontsize=14, fontweight='bold')
        
        # Add value labels
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height()/2., f'{width:.1f}%',
                   ha='left', va='center', fontweight='bold', fontsize=11)
        
        st.pyplot(fig)
        plt.close()
    
    st.markdown("---")
    
    # Payment Method Analysis
    if 'PaymentMethod' in df.columns:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Payment Method Distribution")
            fig, ax = plt.subplots(figsize=(8, 6))
            payment_counts = df['PaymentMethod'].value_counts()
            ax.pie(payment_counts.values, labels=payment_counts.index, autopct='%1.1f%%',
                   startangle=90, colors=sns.color_palette('Set3'))
            ax.set_title('Payment Method Distribution', fontsize=14, fontweight='bold')
            st.pyplot(fig)
            plt.close()
        
        with col2:
            st.subheader("Payment Method vs Churn")
            fig, ax = plt.subplots(figsize=(8, 6))
            payment_churn_rate = df.groupby('PaymentMethod')['Churn'].apply(lambda x: (x == 'Yes').sum() / len(x) * 100)
            bars = ax.bar(payment_churn_rate.index, payment_churn_rate.values, color='#3498db', edgecolor='black')
            ax.set_xlabel('Payment Method', fontsize=12, fontweight='bold')
            ax.set_ylabel('Churn Rate (%)', fontsize=12, fontweight='bold')
            ax.set_title('Churn Rate by Payment Method', fontsize=14, fontweight='bold')
            plt.xticks(rotation=30, ha='right')
            st.pyplot(fig)
            plt.close()
    
    # Insights
    st.markdown("---")
    st.markdown("### 💡 Key Insights")
    
    if 'Contract' in df.columns:
        month_to_month_churn = contract_churn_rate.get('Month-to-month', 0)
        one_year_churn = contract_churn_rate.get('One year', 0)
        two_year_churn = contract_churn_rate.get('Two year', 0)
        
        st.markdown(f"""
        <div class="insight-box">
        <strong>💼 Contract & Service Patterns:</strong><br>
        • Month-to-month contracts have the highest churn rate at <strong>{month_to_month_churn:.1f}%</strong><br>
        • One-year contracts: <strong>{one_year_churn:.1f}%</strong> churn rate<br>
        • Two-year contracts: <strong>{two_year_churn:.1f}%</strong> churn rate (most stable)<br>
        • Longer contract commitments significantly reduce churn<br>
        • Electronic check users may have higher churn rates
        </div>
        """, unsafe_allow_html=True)

# ==================== FINANCIAL ANALYSIS PAGE ====================
elif selected_page == "💰 Financial Analysis":
    st.header("💰 Financial Analysis")
    
    # Key Financial Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    if 'MonthlyCharges' in df.columns:
        avg_monthly = df['MonthlyCharges'].mean()
        avg_monthly_churned = df[df['Churn'] == 'Yes']['MonthlyCharges'].mean()
        avg_monthly_retained = df[df['Churn'] == 'No']['MonthlyCharges'].mean()
        
        with col1:
            st.metric("Avg Monthly Charge", f"${avg_monthly:.2f}")
        with col2:
            st.metric("Avg (Churned)", f"${avg_monthly_churned:.2f}", 
                     delta=f"{((avg_monthly_churned-avg_monthly)/avg_monthly*100):.1f}%")
        with col3:
            st.metric("Avg (Retained)", f"${avg_monthly_retained:.2f}",
                     delta=f"{((avg_monthly_retained-avg_monthly)/avg_monthly*100):.1f}%")
    
    if 'TotalCharges' in df.columns:
        avg_total = df['TotalCharges'].mean()
        with col4:
            st.metric("Avg Total Charges", f"${avg_total:.2f}")
    
    st.markdown("---")
    
    # col1 = st.columns(1)
    
    # Monthly Charges Distribution
    if 'MonthlyCharges' in df.columns:
    
        st.subheader("Monthly Charges Distribution")
        fig, ax = plt.subplots(figsize=(8, 6))
        df[df['Churn'] == 'No']['MonthlyCharges'].hist(bins=30, alpha=0.7, label='Retained', color='#2ecc71', ax=ax, edgecolor='black')

        df[df['Churn'] == 'Yes']['MonthlyCharges'].hist(bins=30, alpha=0.7, label='Churned', color='#e74c3c', ax=ax, edgecolor='black')

        ax.set_xlabel('Monthly Charges ($)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Number of Customers', fontsize=12, fontweight='bold')
        ax.set_title('Monthly Charges by Churn Status', fontsize=14, fontweight='bold')
        ax.legend()
        st.pyplot(fig)
        plt.close()
        
        # Box Plot
        # with col2:
        #     st.subheader("Monthly Charges Comparison")
        #     fig, ax = plt.subplots(figsize=(8, 6))
        #     df.boxplot(column='MonthlyCharges', by='Churn', ax=ax, 
        #                patch_artist=True, boxprops=dict(facecolor='lightblue'))
        #     ax.set_xlabel('Churn Status', fontsize=12, fontweight='bold')
        #     ax.set_ylabel('Monthly Charges ($)', fontsize=12, fontweight='bold')
        #     ax.set_title('Monthly Charges by Churn Status', fontsize=14, fontweight='bold')
        #     plt.suptitle('')
        #     st.pyplot(fig)
        #     plt.close()
    
    st.markdown("---")
    
    # Total Charges Analysis
    col1 = st.columns(1)
    
    # if 'TotalCharges' in df.columns:
    #     with col1:
    #         st.subheader("Total Charges vs Churn")
    #         fig, ax = plt.subplots(figsize=(8, 6))
    #         df.boxplot(column='TotalCharges', by='Churn', ax=ax,
    #                    patch_artist=True, boxprops=dict(facecolor='lightcoral'))
    #         ax.set_xlabel('Churn Status', fontsize=12, fontweight='bold')
    #         ax.set_ylabel('Total Charges ($)', fontsize=12, fontweight='bold')
    #         ax.set_title('Total Charges by Churn Status', fontsize=14, fontweight='bold')
    #         plt.suptitle('')
    #         st.pyplot(fig)
    #         plt.close()
    
    if 'MonthlyCharges' in df.columns:
        # with col1:
        st.subheader("Charge Range Distribution")
            # Create charge ranges
        df['ChargeRange'] = pd.cut(df['MonthlyCharges'], 
                                        bins=[0, 40, 70, 100, 150],
                                        labels=['Low ($0-40)', 'Medium ($40-70)', 'High ($70-100)', 'Very High ($100+)'])
            
        fig, ax = plt.subplots(figsize=(8, 6))
        charge_range_churn = pd.crosstab(df['ChargeRange'], df['Churn'], normalize='index') * 100

        charge_range_churn.plot(kind='bar', ax=ax, color=COLORS['churn'], edgecolor='black')

        ax.set_xlabel('Monthly Charge Range', fontsize=12, fontweight='bold')
        ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
        ax.set_title('Churn Rate by Charge Range', fontsize=14, fontweight='bold')
        ax.legend(title='Churn', labels=['No', 'Yes'])
        plt.xticks(rotation=30, ha='right')
        st.pyplot(fig)
        plt.close()
    
    # Insights
    st.markdown("---")
    st.markdown("### 💡 Key Insights")
    
    if 'MonthlyCharges' in df.columns:
        diff = avg_monthly_churned - avg_monthly_retained
        
        st.markdown(f"""
        <div class="insight-box">
        <strong>💰 Financial Patterns:</strong><br>
        • Churned customers have {'higher' if diff > 0 else 'lower'} average monthly charges (<strong>${avg_monthly_churned:.2f}</strong>) compared to retained customers (<strong>${avg_monthly_retained:.2f}</strong>)<br>
        • The difference is <strong>${abs(diff):.2f}</strong> per month<br>
        • {'Higher charges may indicate dissatisfaction with value' if diff > 0 else 'Price-sensitive customers may be looking for better deals'}<br>
        • Total charges are typically lower for churned customers, suggesting early departure
        </div>
        """, unsafe_allow_html=True)

# ==================== TENURE ANALYSIS PAGE ====================
elif selected_page == "⏱️ Tenure Analysis":
    st.header("⏱️ Customer Tenure Analysis")
    
    if 'tenure' in df.columns:
        # Tenure distribution
        st.subheader("Tenure Distribution by Churn Status")
        fig, ax = plt.subplots(figsize=(14, 6))
        df[df['Churn'] == 'No']['tenure'].hist(bins=50, alpha=0.7, label='Retained', color='#2ecc71', ax=ax, edgecolor='black')
        df[df['Churn'] == 'Yes']['tenure'].hist(bins=50, alpha=0.7, label='Churned', color='#e74c3c', ax=ax, edgecolor='black')
        ax.set_xlabel('Tenure (months)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Number of Customers', fontsize=12, fontweight='bold')
        ax.set_title('Customer Tenure Distribution', fontsize=14, fontweight='bold')
        ax.legend()
        ax.axvline(x=12, color='orange', linestyle='--', linewidth=2, label='1 Year Mark')
        st.pyplot(fig)
        plt.close()
        
        st.markdown("---")
        
        st.subheader("Churn Rate by Tenure Range")
        df['TenureRange'] = pd.cut(df['tenure'], 
                                        bins=[0, 12, 24, 48, 100],
                                        labels=['0-12 months', '12-24 months', '24-48 months', '48+ months'])
            
        tenure_range_churn = df.groupby('TenureRange')['Churn'].apply(lambda x: (x == 'Yes').sum() / len(x) * 100)
            
        fig, ax = plt.subplots(figsize=(8, 6))
        bars = ax.bar(tenure_range_churn.index, tenure_range_churn.values, 
                         color=['#e74c3c', '#f39c12', '#3498db', '#2ecc71'], edgecolor='black')
        ax.set_xlabel('Tenure Range', fontsize=12, fontweight='bold')
        ax.set_ylabel('Churn Rate (%)', fontsize=12, fontweight='bold')
        ax.set_title('Churn Rate by Tenure Range', fontsize=14, fontweight='bold')
        plt.xticks(rotation=15)
            
            # Add value labels
        for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')
            
        st.pyplot(fig)
        plt.close()
        
        # # Box plot
        # with col2:
        #     st.subheader("Tenure Comparison")
        #     fig, ax = plt.subplots(figsize=(8, 6))
        #     df.boxplot(column='tenure', by='Churn', ax=ax,
        #                patch_artist=True, boxprops=dict(facecolor='lightyellow'))
        #     ax.set_xlabel('Churn Status', fontsize=12, fontweight='bold')
        #     ax.set_ylabel('Tenure (months)', fontsize=12, fontweight='bold')
        #     ax.set_title('Tenure Distribution by Churn', fontsize=14, fontweight='bold')
        #     plt.suptitle('')
        #     st.pyplot(fig)
        #     plt.close()
     
        # Insights
        st.markdown("---")
        st.markdown("### 💡 Key Insights")
        
        first_year_churn = tenure_range_churn.iloc[0]
        
        st.markdown(f"""
        <div class="insight-box">
        <strong>⏱️ Tenure Patterns:</strong><br>
        • First year is critical: <strong>{first_year_churn:.1f}%</strong> of customers in 0-12 month range churn<br>
        • Churn risk decreases significantly after the first year<br>
        • Focus retention efforts on new customers in their first 12 months
        </div>
        """, unsafe_allow_html=True)

# ==================== CORRELATION INSIGHTS PAGE ====================
elif selected_page == "🔍 Correlation Insights":
    st.header("🔍 Correlation & Relationship Analysis")
    
    # Prepare numeric data for correlation
    numeric_df = df.copy()
    numeric_df['Churn_Binary'] = (numeric_df['Churn'] == 'Yes').astype(int)
    
    # Add other binary columns if they exist
    if 'SeniorCitizen' in df.columns:
        numeric_df['SeniorCitizen_Binary'] = numeric_df['SeniorCitizen']
    if 'Partner' in df.columns:
        numeric_df['Partner_Binary'] = (numeric_df['Partner'] == 'Yes').astype(int)
    if 'Dependents' in df.columns:
        numeric_df['Dependents_Binary'] = (numeric_df['Dependents'] == 'Yes').astype(int)
    
    # Contract encoding (higher = more commitment)
    if 'Contract' in df.columns:
        contract_map = {'Month-to-month': 1, 'One year': 2, 'Two year': 3}
        numeric_df['Contract_Encoded'] = numeric_df['Contract'].map(contract_map)
    
    # Select relevant columns for correlation
    corr_cols = ['Churn_Binary']
    label_map = {'Churn_Binary': 'Churn'}
    
    if 'tenure' in df.columns:
        corr_cols.append('tenure')
        label_map['tenure'] = 'Tenure'
    if 'MonthlyCharges' in df.columns:
        corr_cols.append('MonthlyCharges')
        label_map['MonthlyCharges'] = 'Monthly Charges'
    if 'TotalCharges' in df.columns:
        corr_cols.append('TotalCharges')
        label_map['TotalCharges'] = 'Total Charges'
    if 'SeniorCitizen_Binary' in numeric_df.columns:
        corr_cols.append('SeniorCitizen_Binary')
        label_map['SeniorCitizen_Binary'] = 'Senior Citizen'
    if 'Partner_Binary' in numeric_df.columns:
        corr_cols.append('Partner_Binary')
        label_map['Partner_Binary'] = 'Has Partner'
    if 'Dependents_Binary' in numeric_df.columns:
        corr_cols.append('Dependents_Binary')
        label_map['Dependents_Binary'] = 'Has Dependents'
    if 'Contract_Encoded' in numeric_df.columns:
        corr_cols.append('Contract_Encoded')
        label_map['Contract_Encoded'] = 'Contract Length'
    
    corr_data = numeric_df[corr_cols]
    
    # Correlation matrix
    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(12, 8))
    correlation = corr_data.corr()
    
    sns.heatmap(correlation, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold', pad=20)
    
    # Use better labels
    labels = [label_map.get(col, col) for col in correlation.columns]
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_yticklabels(labels, rotation=0)
    
    st.pyplot(fig)
    plt.close()
    
    st.markdown("---")
    
    # Top correlations with churn
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Correlations with Churn")
        churn_corr = correlation['Churn_Binary'].drop('Churn_Binary').sort_values(ascending=False)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        colors = ['#2ecc71' if x > 0 else '#e74c3c' for x in churn_corr.values]
        bars = ax.barh(range(len(churn_corr)), churn_corr.values, color=colors, edgecolor='black')
        ax.set_yticks(range(len(churn_corr)))
        ax.set_yticklabels([label_map.get(col, col) for col in churn_corr.index])
        ax.set_xlabel('Correlation Coefficient', fontsize=12, fontweight='bold')
        ax.set_title('Feature Correlation with Churn', fontsize=14, fontweight='bold')
        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
        
        # Add value labels
        for i, (bar, val) in enumerate(zip(bars, churn_corr.values)):
            ax.text(val, bar.get_y() + bar.get_height()/2., f'{val:.3f}',
                   ha='left' if val > 0 else 'right', va='center', fontweight='bold', fontsize=10)
        
        st.pyplot(fig)
        plt.close()
    
    with col2:
        st.subheader("Key Relationships")
        
        # Scatter plot: Tenure vs Monthly Charges (if both exist)
        if 'tenure' in df.columns and 'MonthlyCharges' in df.columns:
            fig, ax = plt.subplots(figsize=(8, 6))
            churned = df[df['Churn'] == 'Yes']
            retained = df[df['Churn'] == 'No']
            
            ax.scatter(retained['tenure'], retained['MonthlyCharges'], 
                      alpha=0.5, s=30, c='#2ecc71', label='Retained', edgecolors='black', linewidth=0.5)
            ax.scatter(churned['tenure'], churned['MonthlyCharges'], 
                      alpha=0.5, s=30, c='#e74c3c', label='Churned', edgecolors='black', linewidth=0.5)
            
            ax.set_xlabel('Tenure (months)', fontsize=12, fontweight='bold')
            ax.set_ylabel('Monthly Charges ($)', fontsize=12, fontweight='bold')
            ax.set_title('Tenure vs Monthly Charges (by Churn)', fontsize=14, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            st.pyplot(fig)
            plt.close()
    
    # Multi-factor analysis
    if 'Contract' in df.columns and 'InternetService' in df.columns:
        st.markdown("---")
        st.subheader("Combined Factor Analysis: Contract Type & Internet Service")
        
        # Create pivot table
        pivot = pd.crosstab([df['Contract'], df['InternetService']], df['Churn'], normalize='index') * 100
        
        fig, ax = plt.subplots(figsize=(14, 6))
        pivot.plot(kind='bar', ax=ax, color=COLORS['churn'], edgecolor='black', width=0.8)
        ax.set_xlabel('Contract Type & Internet Service', fontsize=12, fontweight='bold')
        ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
        ax.set_title('Churn Rate by Contract Type and Internet Service', fontsize=14, fontweight='bold')
        ax.legend(title='Churn', labels=['No', 'Yes'])
        plt.xticks(rotation=45, ha='right')
        st.pyplot(fig)
        plt.close()
    
    # Insights
    st.markdown("---")
    st.markdown("### 💡 Key Insights")
    
    top_negative = churn_corr.idxmin()
    top_negative_val = churn_corr.min()
    
    st.markdown(f"""
    <div class="insight-box">
    <strong>🔍 Correlation Insights:</strong><br>
    • <strong>{label_map.get(top_negative, top_negative)}</strong> has the strongest correlation with churn (<strong>{top_negative_val:.3f}</strong>)<br>
    • Features with negative correlation reduce churn probability<br>
    • Features with positive correlation increase churn probability<br>
    • Look for patterns where multiple factors combine to create high-risk segments<br>
    • Focus retention efforts on customers with multiple high-risk factors
    </div>
    """, unsafe_allow_html=True)

# Footer
st.sidebar.markdown("---")
st.sidebar.info("""
Navigation tips:
- Navigate through different pages using the sidebar
- Each page provides unique insights into customer churn
- Look for patterns and correlations across different factors
""")

st.sidebar.markdown("---")
st.sidebar.markdown("### 📌 About")
st.sidebar.markdown(f"""
**Dataset:** {len(df):,} customers loaded from CSV
""")