import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from scipy.integrate import odeint
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Dashboard Analisis & Simulasi",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for cleaner theme
st.markdown("""
    <style>
    .main {
        padding-top: 2rem;
    }
    .stButton>button {
        width: 100%;
    }
    h1, h2, h3 {
        color: #1f77b4;
    }
    </style>
    """, unsafe_allow_html=True)

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv('store_sales.csv')
    df['date'] = pd.to_datetime(df['date'])
    return df

df = load_data()

# Sidebar Navigation
st.sidebar.title("📊 Navigasi Dashboard")
page = st.sidebar.radio(
    "Pilih Halaman:",
    ["Analisis Investigasi (TA-12)", "Simulasi Predator-Prey (TA-13)"],
    index=0
)

# ============================================================================
# PAGE 1: ANALISIS INVESTIGASI (TA-12)
# ============================================================================
if page == "Analisis Investigasi (TA-12)":
    st.title("🔍 Analisis Investigasi - EDA Journal")
    st.markdown("---")
    
    # Sidebar filter for Store ID
    st.sidebar.markdown("### 🏪 Filter Analisis")
    available_stores = sorted(df['store'].unique())
    selected_store = st.sidebar.selectbox(
        "Pilih Store ID:",
        available_stores,
        index=0
    )
    
    # Filter data for selected store
    store_data = df[df['store'] == selected_store].copy()
    store_data = store_data.sort_values('date')
    store_data.set_index('date', inplace=True)
    sales_series = store_data['sales']
    
    # PART 1: SETUP
    st.header("📋 Part 1: Setup - Memulai Investigasi")
    st.write("""
    **Detektif's Log - Entry #1:**
    
    Kasus ini dimulai dengan dataset penjualan toko yang misterius. Sebagai detektif data, 
    tugas saya adalah mengungkap pola tersembunyi dalam data penjualan Store {}.
    
    **Fakta-fakta awal:**
    - Periode data: {} hingga {}
    - Total observasi: {} hari
    - Rentang nilai penjualan: ${:.2f} - ${:.2f}
    - Rata-rata penjualan harian: ${:.2f}
    
    Mari kita mulai investigasi mendalam...
    """.format(
        selected_store,
        sales_series.index.min().strftime('%Y-%m-%d'),
        sales_series.index.max().strftime('%Y-%m-%d'),
        len(sales_series),
        sales_series.min(),
        sales_series.max(),
        sales_series.mean()
    ))
    
    # Display basic info table
    st.subheader("📊 Statistik Deskriptif")
    desc_stats = sales_series.describe()
    desc_df = pd.DataFrame({
        'Statistik': desc_stats.index,
        'Nilai': desc_stats.values
    })
    st.dataframe(desc_df, use_container_width=True)
    
    st.markdown("---")
    
    # PART 2: VISUAL
    st.header("📈 Part 2: Visual - Melihat Pola Tersembunyi")
    st.write("""
    **Detektif's Log - Entry #2:**
    
    Seorang detektif yang baik selalu memulai dengan observasi visual. Grafik time series 
    akan mengungkapkan pola-pola yang tidak terlihat dalam tabel angka. Mari kita periksa 
    apakah ada tren, musiman, atau anomali yang mencurigakan...
    """)
    
    # Time series plot
    fig1, ax1 = plt.subplots(figsize=(12, 6))
    ax1.plot(sales_series.index, sales_series.values, linewidth=1.5, color='#1f77b4')
    ax1.set_title(f'Time Series Penjualan Store {selected_store}', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Tanggal', fontsize=12)
    ax1.set_ylabel('Penjualan ($)', fontsize=12)
    ax1.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig1)
    
    # Distribution plot
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    ax2.hist(sales_series.values, bins=50, color='#2ca02c', alpha=0.7, edgecolor='black')
    ax2.axvline(sales_series.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: ${sales_series.mean():.2f}')
    ax2.axvline(sales_series.median(), color='blue', linestyle='--', linewidth=2, label=f'Median: ${sales_series.median():.2f}')
    ax2.set_title(f'Distribusi Penjualan Store {selected_store}', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Penjualan ($)', fontsize=12)
    ax2.set_ylabel('Frekuensi', fontsize=12)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig2)
    
    st.markdown("---")
    
    # PART 3: DECOMPOSITION
    st.header("🔬 Part 3: Decomposition - Membongkar Komponen")
    st.write("""
    **Detektif's Log - Entry #3:**
    
    Setiap time series dapat dipecah menjadi komponen-komponennya: Trend, Seasonal, dan Residual.
    Ini seperti membongkar mesin untuk melihat bagian-bagiannya. Decomposition akan membantu 
    kita memahami struktur data yang lebih dalam...
    """)
    
    # Perform decomposition
    try:
        decomposition = seasonal_decompose(sales_series, model='additive', period=7)  # Weekly seasonality
        
        fig3, axes = plt.subplots(4, 1, figsize=(14, 10))
        
        # Original
        axes[0].plot(decomposition.observed, color='#1f77b4', linewidth=1.5)
        axes[0].set_title('Original Time Series', fontweight='bold')
        axes[0].set_ylabel('Penjualan')
        axes[0].grid(True, alpha=0.3)
        
        # Trend
        axes[1].plot(decomposition.trend, color='#ff7f0e', linewidth=1.5)
        axes[1].set_title('Trend Component', fontweight='bold')
        axes[1].set_ylabel('Trend')
        axes[1].grid(True, alpha=0.3)
        
        # Seasonal
        axes[2].plot(decomposition.seasonal, color='#2ca02c', linewidth=1.5)
        axes[2].set_title('Seasonal Component', fontweight='bold')
        axes[2].set_ylabel('Seasonal')
        axes[2].grid(True, alpha=0.3)
        
        # Residual
        axes[3].plot(decomposition.resid, color='#d62728', linewidth=1.5)
        axes[3].set_title('Residual Component', fontweight='bold')
        axes[3].set_ylabel('Residual')
        axes[3].set_xlabel('Tanggal')
        axes[3].grid(True, alpha=0.3)
        
        plt.tight_layout()
        st.pyplot(fig3)
        
        # Decomposition statistics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Variance Trend", f"{decomposition.trend.var():.2f}")
        with col2:
            st.metric("Variance Seasonal", f"{decomposition.seasonal.var():.2f}")
        with col3:
            st.metric("Variance Residual", f"{decomposition.resid.var():.2f}")
            
    except Exception as e:
        st.error(f"Error dalam decomposition: {str(e)}")
    
    st.markdown("---")
    
    # PART 4: HEALTH CHECK
    st.header("🏥 Part 4: Health Check - Uji Stasioneritas")
    st.write("""
    **Detektif's Log - Entry #4:**
    
    Sebelum melakukan analisis lebih lanjut, kita perlu memastikan kesehatan data. 
    Uji Augmented Dickey-Fuller (ADF) akan memberitahu kita apakah data sudah stasioner 
    atau masih mengandung unit root. Ini adalah langkah kritis dalam investigasi...
    """)
    
    # Perform ADF test
    adf_result = adfuller(sales_series.dropna())
    
    st.subheader("📋 Hasil Uji ADF (Augmented Dickey-Fuller)")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Statistik Uji:**")
        st.write(f"- ADF Statistic: {adf_result[0]:.6f}")
        st.write(f"- p-value: {adf_result[1]:.6f}")
        st.write(f"- Critical Value (1%): {adf_result[4]['1%']:.6f}")
        st.write(f"- Critical Value (5%): {adf_result[4]['5%']:.6f}")
        st.write(f"- Critical Value (10%): {adf_result[4]['10%']:.6f}")
    
    with col2:
        st.write("**Interpretasi:**")
        if adf_result[1] <= 0.05:
            st.success("✅ **Data STASIONER** (p-value ≤ 0.05)")
            st.write("Data tidak mengandung unit root. Dapat langsung digunakan untuk analisis lebih lanjut.")
        else:
            st.warning("⚠️ **Data TIDAK STASIONER** (p-value > 0.05)")
            st.write("Data mengandung unit root. Perlu dilakukan differencing untuk membuat data stasioner.")
        
        if adf_result[0] < adf_result[4]['5%']:
            st.info("ADF statistic lebih kecil dari critical value 5%, mengindikasikan stasioneritas.")
        else:
            st.info("ADF statistic lebih besar dari critical value 5%, mengindikasikan non-stasioneritas.")
    
    st.write("""
    **Kesimpulan Investigasi:**
    
    Setelah melakukan analisis menyeluruh pada Store {}, kita telah mengungkap berbagai 
    aspek penting dari data penjualan. Pola-pola yang ditemukan dapat digunakan untuk 
    membuat keputusan bisnis yang lebih baik dan prediksi yang lebih akurat.
    """.format(selected_store))

# ============================================================================
# PAGE 2: SIMULASI PREDATOR-PREY (TA-13)
# ============================================================================
elif page == "Simulasi Predator-Prey (TA-13)":
    st.title("🦁 Simulasi Predator-Prey (Lotka-Volterra)")
    st.markdown("---")
    
    st.write("""
    **Model Lotka-Volterra untuk Interaksi Toko**
    
    Dalam simulasi ini, kita akan memodelkan interaksi antara dua toko menggunakan 
    persamaan diferensial Lotka-Volterra:
    
    - **Store 1 (X)** sebagai "prey" (mangsa)
    - **Store 2 (Y)** sebagai "predator" (pemangsa)
    
    Model ini menggambarkan bagaimana penjualan kedua toko saling mempengaruhi.
    """)
    
    # Get data for Store 1 and Store 2
    store1_data = df[df['store'] == 1].copy()
    if len(store1_data) == 0:
        st.error("Store 1 tidak ditemukan dalam dataset!")
        st.stop()
    
    store1_data = store1_data.sort_values('date')
    store1_data.set_index('date', inplace=True)
    store1_sales = store1_data['sales'].values
    
    store2_data = df[df['store'] == 2].copy()
    if len(store2_data) == 0:
        st.error("Store 2 tidak ditemukan dalam dataset!")
        st.stop()
    
    store2_data = store2_data.sort_values('date')
    store2_data.set_index('date', inplace=True)
    store2_sales = store2_data['sales'].values
    
    # Normalize data to similar scale for simulation
    store1_normalized = (store1_sales - store1_sales.min()) / (store1_sales.max() - store1_sales.min()) * 100
    store2_normalized = (store2_sales - store2_sales.min()) / (store2_sales.max() - store2_sales.min()) * 100
    
    # Time points
    t_data = np.arange(len(store1_sales))
    
    # Sidebar parameters
    st.sidebar.markdown("### ⚙️ Parameter Simulasi")
    st.sidebar.markdown("Tuning parameter untuk mencocokkan grafik simulasi dengan data asli:")
    
    alpha = st.sidebar.slider(
        "α (Alpha) - Growth rate of X (Store 1)",
        min_value=0.0,
        max_value=2.0,
        value=0.1,
        step=0.01,
        help="Tingkat pertumbuhan alami Store 1"
    )
    
    beta = st.sidebar.slider(
        "β (Beta) - Predation rate",
        min_value=0.0,
        max_value=2.0,
        value=0.02,
        step=0.01,
        help="Tingkat predasi Store 2 terhadap Store 1"
    )
    
    gamma = st.sidebar.slider(
        "γ (Gamma) - Death rate of Y (Store 2)",
        min_value=0.0,
        max_value=2.0,
        value=0.3,
        step=0.01,
        help="Tingkat kematian alami Store 2"
    )
    
    delta = st.sidebar.slider(
        "δ (Delta) - Conversion efficiency",
        min_value=0.0,
        max_value=2.0,
        value=0.01,
        step=0.01,
        help="Efisiensi konversi Store 2 dalam memanfaatkan Store 1"
    )
    
    # Initial conditions
    x0 = store1_normalized[0]
    y0 = store2_normalized[0]
    
    # Lotka-Volterra equations
    def lotka_volterra(state, t, alpha, beta, gamma, delta):
        x, y = state
        dxdt = alpha * x - beta * x * y
        dydt = -gamma * y + delta * x * y
        return [dxdt, dydt]
    
    # Solve ODE
    initial_state = [x0, y0]
    t_sim = np.linspace(0, len(t_data)-1, len(t_data))
    
    solution = odeint(lotka_volterra, initial_state, t_sim, args=(alpha, beta, gamma, delta))
    x_sim = solution[:, 0]
    y_sim = solution[:, 1]
    
    # Chart 1: Time Series Comparison
    st.header("📊 Time Series Comparison")
    st.write("""
    Grafik ini membandingkan data asli (scatter/dashed) dengan hasil simulasi (solid line).
    Gunakan slider di sidebar untuk menyesuaikan parameter dan mencocokkan kurva simulasi dengan data aktual.
    """)
    
    fig4, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    # Store 1 (X) - Prey
    ax1.scatter(t_data, store1_normalized, alpha=0.5, color='blue', s=10, label='Data Asli Store 1 (X)', marker='o')
    ax1.plot(t_data, store1_normalized, 'b--', alpha=0.3, linewidth=1)
    ax1.plot(t_sim, x_sim, 'b-', linewidth=2, label='Simulasi Store 1 (X)')
    ax1.set_title('Store 1 (X) - Prey: Perbandingan Data Asli vs Simulasi', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Hari', fontsize=12)
    ax1.set_ylabel('Penjualan (Normalized)', fontsize=12)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Store 2 (Y) - Predator
    ax2.scatter(t_data, store2_normalized, alpha=0.5, color='red', s=10, label='Data Asli Store 2 (Y)', marker='o')
    ax2.plot(t_data, store2_normalized, 'r--', alpha=0.3, linewidth=1)
    ax2.plot(t_sim, y_sim, 'r-', linewidth=2, label='Simulasi Store 2 (Y)')
    ax2.set_title('Store 2 (Y) - Predator: Perbandingan Data Asli vs Simulasi', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Hari', fontsize=12)
    ax2.set_ylabel('Penjualan (Normalized)', fontsize=12)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    st.pyplot(fig4)
    
    st.markdown("---")
    
    # Chart 2: Phase Portrait
    st.header("🔄 Phase Portrait")
    st.write("""
    Phase portrait menunjukkan hubungan interaksi antara Store 1 (X) dan Store 2 (Y).
    Setiap titik pada grafik mewakili keadaan sistem pada waktu tertentu.
    """)
    
    fig5, ax3 = plt.subplots(figsize=(10, 8))
    
    # Phase portrait - data asli
    ax3.scatter(store1_normalized, store2_normalized, alpha=0.5, color='gray', s=20, label='Data Asli', marker='o')
    ax3.plot(store1_normalized, store2_normalized, 'gray', linestyle='--', alpha=0.3, linewidth=1)
    
    # Phase portrait - simulasi
    ax3.plot(x_sim, y_sim, 'purple', linewidth=2, label='Simulasi Lotka-Volterra')
    ax3.scatter(x_sim[0], y_sim[0], color='green', s=100, marker='o', label='Start Point', zorder=5)
    ax3.scatter(x_sim[-1], y_sim[-1], color='red', s=100, marker='s', label='End Point', zorder=5)
    
    ax3.set_title('Phase Portrait: Interaksi Store 1 (X) vs Store 2 (Y)', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Store 1 (X) - Prey', fontsize=12)
    ax3.set_ylabel('Store 2 (Y) - Predator', fontsize=12)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    st.pyplot(fig5)
    
    st.markdown("---")
    
    # Interpretation
    st.header("📝 Interpretasi Hasil")
    st.write("""
    **Narasi Interpretasi:**
    
    Berdasarkan simulasi Lotka-Volterra dengan parameter yang dipilih:
    - **α = {:.2f}**: Tingkat pertumbuhan alami Store 1
    - **β = {:.2f}**: Tingkat predasi Store 2 terhadap Store 1
    - **γ = {:.2f}**: Tingkat kematian alami Store 2
    - **δ = {:.2f}**: Efisiensi konversi Store 2
    
    **Analisis Interaksi:**
    
    1. **Dinamika Populasi**: Model Lotka-Volterra menunjukkan siklus predator-prey klasik 
       dimana ketika Store 1 (prey) meningkat, Store 2 (predator) juga akan meningkat 
       karena lebih banyak sumber daya. Namun, peningkatan Store 2 akan mengurangi Store 1, 
       yang pada akhirnya akan mengurangi Store 2 juga, dan siklus berulang.
    
    2. **Phase Portrait**: Pola pada phase portrait menunjukkan bagaimana kedua toko saling 
       mempengaruhi. Jika kurva membentuk loop tertutup, ini mengindikasikan siklus periodik. 
       Jika kurva spiral ke dalam atau ke luar, ini menunjukkan stabilitas atau ketidakstabilan sistem.
    
    3. **Keselarasan dengan Data**: Dengan menyesuaikan parameter menggunakan slider, 
       kita dapat mencoba mencocokkan pola simulasi dengan data aktual. Ini membantu 
       memahami apakah model Lotka-Volterra dapat menjelaskan dinamika penjualan antara kedua toko.
    
    4. **Implikasi Bisnis**: Jika model ini cocok dengan data, kita dapat memprediksi 
       bagaimana perubahan penjualan di satu toko akan mempengaruhi toko lainnya, 
       memungkinkan strategi bisnis yang lebih terinformasi.
    
    **Catatan**: Model ini adalah simplifikasi dari realitas. Dalam praktiknya, 
    banyak faktor lain (promosi, liburan, kompetisi eksternal) juga mempengaruhi penjualan.
    """.format(alpha, beta, gamma, delta))
    
    # Display parameter summary
    st.subheader("📋 Ringkasan Parameter")
    param_df = pd.DataFrame({
        'Parameter': ['α (Alpha)', 'β (Beta)', 'γ (Gamma)', 'δ (Delta)'],
        'Nilai': [alpha, beta, gamma, delta],
        'Deskripsi': [
            'Growth rate of X (Store 1)',
            'Predation rate',
            'Death rate of Y (Store 2)',
            'Conversion efficiency'
        ]
    })
    st.dataframe(param_df, use_container_width=True)

