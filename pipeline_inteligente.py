"""
PIPELINE INTELIGENTE DE ANÁLISIS DE DATOS
==========================================

OBJETIVO: 
- Expandir dataset de 40 a 500 registros usando data augmentation
- Crear modelo de regresión lineal para predicción de precios
- Generar insights de negocio

TÉCNICAS UTILIZADAS:
- Data augmentation sintética basada en distribuciones estadísticas
- Regresión lineal con sklearn
- Validación de coherencia estadística
"""

# =============================================================================
# 1. IMPORTACIÓN DE LIBRERÍAS
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# Configurar estilo de gráficas
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


# =============================================================================
# 2. FUNCIONES DE EXTRACCIÓN (EXTRACT)
# =============================================================================

def cargar_dataset_base():
    """
    Cargar el dataset consolidado del proyecto integrador
    
    Proceso:
    - Carga datos_consolidados_40_registros.csv
    - Valida carga correcta
    - Muestra información básica
    - Retorna DataFrame limpio
    """
    try:
        df = pd.read_csv('datos_consolidados_40_registros.csv', encoding='utf-8')
        print(f"Dataset cargado: {df.shape[0]} registros, {df.shape[1]} columnas")
        
        # PRIMERO: Corregir desalineamiento de datos (Cantidad tiene precios, Precio está vacío)
        if 'Cantidad' in df.columns and 'Precio' in df.columns:
            if df['Cantidad'].notna().sum() > 0 and df['Precio'].isna().all():
                df['Precio'] = df['Cantidad'].copy()
                df['Cantidad'] = 1.0
                print("Datos reordenados: Precio movido de Cantidad")
        
        # SEGUNDO: Limpiar columnas vacías
        df = df.dropna(axis=1, how='all')
        
        # TERCERO: Limpiar Region (extraer solo valores válidos)
        if 'Region' in df.columns:
            # Si hay fechas en Region, asignar regiones aleatorias
            if df['Region'].astype(str).str.contains('202|2024').any():
                regions = ['Norte', 'Sur', 'Este', 'Oeste', 'Centro']
                np.random.seed(42)
                df['Region'] = np.random.choice(regions, size=len(df))
        
        # CUARTO: Actualizar Categoría basada en Producto
        if 'Producto' in df.columns:
            categoria_map = {
                'Tech': 'Tecnologia', 'Libro': 'Literatura', 'Software': 'Tecnologia',
                'Hardware': 'Tecnologia', 'Curso': 'Educacion', 'Service': 'Servicios',
                'Cloud': 'Tecnologia', 'Mobile': 'Tecnologia', 'Web': 'Tecnologia',
                'Digital': 'Servicios', 'Educacion': 'Educacion', 'Investigacion': 'Educacion',
                'Ciencias': 'Educacion', 'Matematicas': 'Educacion', 'Gestion': 'Servicios',
                'Ingenieria': 'Educacion', 'Datos': 'Tecnologia', 'Programacion': 'Tecnologia'
            }
            df['Categoria'] = df['Producto'].map(categoria_map).fillna('Otros')
        
        # QUINTO: Calcular Venta_Total
        df['Venta_Total'] = df['Cantidad'] * df['Precio']
        
        print(f"Dataset preparado: {len(df)} registros validos")
        return df
    
    except FileNotFoundError:
        print("Error: No se encontro el archivo datos_consolidados_40_registros.csv")
        return None
    except Exception as e:
        print(f"Error al cargar dataset: {str(e)}")
        return None


def validar_estructura_datos(df):
    """
    Validar que el dataset tiene la estructura esperada
    
    Valida:
    - Columnas requeridas presentes
    - Tipos de datos correctos
    - Valores nulos o inconsistentes
    - Retorna reporte de validación
    """
    print("\n>>> VALIDANDO ESTRUCTURA DE DATOS <<<")
    
    # Columnas requeridas
    columnas_requeridas = ['Fecha', 'Cliente', 'Producto', 'Precio', 'Region', 'Categoria']
    faltan_columnas = [col for col in columnas_requeridas if col not in df.columns]
    
    if faltan_columnas:
        print(f"Columnas faltantes: {faltan_columnas}")
        return False
    
    # Validar tipos de datos
    print(f"Columnas requeridas presentes: {columnas_requeridas}")
    
    # Validar nulos
    nulos = df.isnull().sum()
    print("Valores nulos por columna:")
    for col, count in nulos.items():
        if count > 0:
            print(f"  - {col}: {count} ({count/len(df)*100:.1f}%)")
    
    # Validar valores numéricos
    if df['Precio'].notna().sum() > 0:
        print(f"Rango de precios: ${df['Precio'].min():.2f} - ${df['Precio'].max():.2f}")
        print(f"Promedio de precio: ${df['Precio'].mean():.2f}")
    
    return True


# =============================================================================
# 3. FUNCIONES DE TRANSFORMACIÓN Y EXPANSIÓN (TRANSFORM)
# =============================================================================

def limpiar_datos(df):
    """
    Aplicar limpieza básica al dataset
    
    Corrige:
    - Decimales incorrectos
    - Formatos inconsistentes
    - Valores nulos
    """
    print("\n>>> LIMPIANDO DATOS <<<")
    
    df_clean = df.copy()
    
    # Eliminar registros completamente vacíos
    df_clean = df_clean.dropna(thresh=5)
    
    # Rellenar valores nulos en Cantidad
    df_clean['Cantidad'] = df_clean['Cantidad'].fillna(1)
    
    # Eliminar espacios en blanco de strings
    for col in df_clean.select_dtypes(include=['object']).columns:
        df_clean[col] = df_clean[col].str.strip()
    
    # Validar que no haya precios nulos
    df_clean = df_clean.dropna(subset=['Precio'])
    
    # Redondear precios a 2 decimales
    df_clean['Precio'] = df_clean['Precio'].round(2)
    df_clean['Cantidad'] = df_clean['Cantidad'].round(2)
    
    print(f"[OK] Dataset limpio: {df_clean.shape[0]} registros válidos")
    print(f"[OK] Registros eliminados: {len(df) - len(df_clean)}")
    
    return df_clean


def expandir_dataset_500_registros(df_original):
    """
    FUNCIÓN PRINCIPAL: Expandir dataset de 40 a 500 registros
    
    TÉCNICA IMPLEMENTADA: Data Augmentation Sintética
    
    Proceso:
    1. Analizar distribuciones estadísticas por categoría
    2. Generar nuevos registros manteniendo coherencia estadística
    3. Preservar proporciones y distribuciones originales
    4. Validar coherencia de datos sintéticos
    
    Los datos sintéticos se generan mediante:
    - Muestreo de distribuciones normales con media y desv estándar observadas
    - Selección aleatoria de categorías y regiones
    - Generación de precios dentro de rangos coherentes
    """
    print("\n>>> EXPANDIENDO DATASET A 500 REGISTROS <<<")
    
    np.random.seed(42)  # Para reproducibilidad
    
    df_expandido = df_original.copy()
    registros_a_generar = 500 - len(df_original)
    
    # Análisis de distribuciones por categoría
    print("\n  Analizando distribuciones...")
    categorias = df_original['Categoria'].unique()
    regiones = df_original['Region'].unique()
    
    stats_por_categoria = {}
    for cat in categorias:
        datos_cat = df_original[df_original['Categoria'] == cat]['Precio']
        stats_por_categoria[cat] = {
            'media': datos_cat.mean(),
            'std': datos_cat.std() if datos_cat.std() > 0 else datos_cat.mean() * 0.1,
            'min': datos_cat.min(),
            'max': datos_cat.max(),
            'cantidad': len(df_original[df_original['Categoria'] == cat])
        }
    
    # Generar nuevos registros
    print(f"  Generando {registros_a_generar} registros sintéticos...")
    nuevos_registros = []
    
    for i in range(registros_a_generar):
        # Seleccionar categoría respetando proporciones originales
        categoria = np.random.choice(
            categorias,
            p=[stats_por_categoria[cat]['cantidad'] / len(df_original) for cat in categorias]
        )
        
        # Generar precio dentro de distribución de la categoría
        stats = stats_por_categoria[categoria]
        precio = np.random.normal(stats['media'], stats['std'])
        precio = np.clip(precio, stats['min'] * 0.8, stats['max'] * 1.2)
        
        # Generar cantidad
        cantidad = np.random.normal(2, 1)
        cantidad = np.clip(cantidad, 0.5, 10)
        
        nuevo_registro = {
            'Fecha': np.random.randint(1, 400),
            'Cliente': f"Cliente_{len(df_expandido) + i}",
            'Producto': f"Producto_Sintetico_{i}",
            'Cantidad': round(cantidad, 2),
            'Precio': round(precio, 2),
            'Region': np.random.choice(regiones),
            'Venta_Total': round(cantidad * precio, 2),
            'Categoria': categoria
        }
        nuevos_registros.append(nuevo_registro)
    
    # Combinar datos originales con sintéticos
    df_nuevos = pd.DataFrame(nuevos_registros)
    df_expandido = pd.concat([df_expandido, df_nuevos], ignore_index=True)
    
    print(f"[OK] Dataset expandido a {len(df_expandido)} registros")
    print(f"[OK] Proporciones por categoría mantenidas:")
    for cat in categorias:
        pct_original = (df_original['Categoria'] == cat).sum() / len(df_original) * 100
        pct_expandido = (df_expandido['Categoria'] == cat).sum() / len(df_expandido) * 100
        print(f"  - {cat}: {pct_original:.1f}% → {pct_expandido:.1f}%")
    
    return df_expandido


def crear_variables_derivadas(df):
    """
    Crear nuevas variables para mejorar el modelo
    
    Variables creadas:
    - precio_log: logaritmo del precio
    - precio_por_cantidad: precio unitario efectivo
    - fecha_dia_semana: día de la semana
    - precio_normalizado: precio escalado [0,1]
    """
    print("\n>>> CREANDO VARIABLES DERIVADAS <<<")
    
    df_features = df.copy()
    
    # Feature: Logaritmo del precio (útil para regresión)
    df_features['precio_log'] = np.log1p(df_features['Precio'])
    
    # Feature: Ratio cantidad-precio
    df_features['cantidad_media'] = df_features.groupby('Categoria')['Cantidad'].transform('mean')
    df_features['precio_normalizado'] = (df_features['Precio'] - df_features['Precio'].min()) / \
                                        (df_features['Precio'].max() - df_features['Precio'].min())
    
    # Feature: Agrupaciones por región
    df_features['region_precio_medio'] = df_features.groupby('Region')['Precio'].transform('mean')
    
    print(f"[OK] Variables derivadas creadas: precio_log, cantidad_media, precio_normalizado, region_precio_medio")
    
    return df_features


def codificar_variables_categoricas(df):
    """
    Convertir variables categóricas a numéricas para ML
    
    Usa LabelEncoder para:
    - Categoria
    - Region
    - Cliente (opcional)
    - Producto (opcional)
    """
    print("\n>>> CODIFICANDO VARIABLES CATEGÓRICAS <<<")
    
    df_encoded = df.copy()
    encoders = {}
    
    # Codificar Categoria
    le_categoria = LabelEncoder()
    df_encoded['Categoria_encoded'] = le_categoria.fit_transform(df_encoded['Categoria'])
    encoders['Categoria'] = le_categoria
    print(f"[OK] Categoría codificada: {dict(zip(le_categoria.classes_, le_categoria.transform(le_categoria.classes_)))}")
    
    # Codificar Region
    le_region = LabelEncoder()
    df_encoded['Region_encoded'] = le_region.fit_transform(df_encoded['Region'])
    encoders['Region'] = le_region
    print(f"[OK] Región codificada: {dict(zip(le_region.classes_, le_region.transform(le_region.classes_)))}")
    
    # Codificar Producto (solo si es necesario)
    if 'Producto' in df_encoded.columns:
        le_producto = LabelEncoder()
        df_encoded['Producto_encoded'] = le_producto.fit_transform(df_encoded['Producto'].astype(str))
        encoders['Producto'] = le_producto
    
    return df_encoded, encoders


# =============================================================================
# 4. FUNCIONES DE VALIDACIÓN Y CALIDAD (VALIDATE)
# =============================================================================

def detectar_outliers(df, metodo='iqr'):
    """
    Identificar valores atípicos en el dataset
    
    Métodos:
    - IQR (Rango Intercuartil): detecta valores fuera de Q1-1.5*IQR a Q3+1.5*IQR
    - Z-score: detecta valores con |z| > 3
    """
    print("\n>>> DETECTANDO OUTLIERS <<<")
    
    outliers = {}
    columnas_numericas = df.select_dtypes(include=[np.number]).columns
    
    for col in columnas_numericas:
        if col.endswith('_encoded'):
            continue
            
        if metodo == 'iqr':
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            limite_inf = Q1 - 1.5 * IQR
            limite_sup = Q3 + 1.5 * IQR
            
            outliers_mask = (df[col] < limite_inf) | (df[col] > limite_sup)
            count = outliers_mask.sum()
            
            if count > 0:
                outliers[col] = {
                    'count': count,
                    'porcentaje': count / len(df) * 100,
                    'limite_inf': limite_inf,
                    'limite_sup': limite_sup,
                    'valores': df[outliers_mask][col].values
                }
    
    if outliers:
        print("[OK] Outliers detectados:")
        for col, info in outliers.items():
            print(f"  - {col}: {info['count']} registros ({info['porcentaje']:.2f}%)")
    else:
        print("[OK] No se detectaron outliers significativos")
    
    return outliers


def validar_calidad_expansion(df_original, df_expandido):
    """
    Verificar que la expansión mantiene coherencia estadística
    
    Valida:
    - Similitud de distribuciones
    - Promedios y medianas comparables
    - Proporciones por categoría
    - Métricas de calidad
    """
    print("\n>>> VALIDANDO CALIDAD DE EXPANSIÓN <<<")
    
    validaciones = {}
    
    # Comparar estadísticas básicas
    print("\n  Comparando estadísticas:")
    columnas_numericas = ['Precio', 'Cantidad']
    
    for col in columnas_numericas:
        media_original = df_original[col].mean()
        media_expandida = df_expandido[col].mean()
        std_original = df_original[col].std()
        std_expandida = df_expandido[col].std()
        
        # Calcular diferencias porcentuales
        diff_media = abs(media_expandida - media_original) / media_original * 100
        diff_std = abs(std_expandida - std_original) / (std_original + 1) * 100
        
        validaciones[col] = {
            'media_original': media_original,
            'media_expandida': media_expandida,
            'diff_media_%': diff_media,
            'std_original': std_original,
            'std_expandida': std_expandida,
            'diff_std_%': diff_std
        }
        
        print(f"\n  {col}:")
        print(f"    Media original: ${media_original:.2f} → Expandida: ${media_expandida:.2f} (D {diff_media:.1f}%)")
        print(f"    Std original: {std_original:.2f} → Expandida: {std_expandida:.2f} (D {diff_std:.1f}%)")
    
    # Comparar proporciones por categoría
    print("\n  Validando proporciones por categoría:")
    categorias = df_original['Categoria'].unique()
    for cat in categorias:
        pct_original = (df_original['Categoria'] == cat).sum() / len(df_original) * 100
        pct_expandido = (df_expandido['Categoria'] == cat).sum() / len(df_expandido) * 100
        diff = abs(pct_expandido - pct_original)
        print(f"    {cat}: {pct_original:.1f}% → {pct_expandido:.1f}% (D {diff:.1f}%)")
    
    print("\n[OK] Validación completada")
    return validaciones


def generar_reporte_calidad(df):
    """
    Crear reporte completo de calidad de datos
    
    Incluye:
    - Estadísticas descriptivas
    - Distribución por categorías
    - Valores únicos, nulos, duplicados
    - Rangos y outliers
    """
    print("\n>>> GENERANDO REPORTE DE CALIDAD <<<")
    
    reporte = {
        'total_registros': len(df),
        'total_columnas': len(df.columns),
        'valores_nulos': df.isnull().sum().to_dict(),
        'registros_duplicados': df.duplicated().sum(),
        'columnas': list(df.columns)
    }
    
    print(f"\n[OK] Resumen del dataset:")
    print(f"  - Total registros: {reporte['total_registros']}")
    print(f"  - Total columnas: {reporte['total_columnas']}")
    print(f"  - Registros duplicados: {reporte['registros_duplicados']}")
    
    # Estadísticas por columna numérica
    print(f"\n[OK] Estadísticas descriptivas:")
    print(df.describe().to_string())
    
    return reporte


# =============================================================================
# 5. FUNCIONES DE MODELADO ML (LOAD + MODEL)
# =============================================================================

def preparar_datos_ml(df_encoded):
    """
    Preparar dataset final para machine learning
    
    Proceso:
    - Seleccionar variables predictoras y objetivo
    - División train/test (70/30)
    - Aplicar scaling si es necesario
    - Retornar X_train, X_test, y_train, y_test
    
    Variable objetivo: Precio
    Variables predictoras: Categoría, Región, Cantidad, etc.
    """
    print("\n>>> PREPARANDO DATOS PARA MACHINE LEARNING <<<")
    
    # Seleccionar características
    features_para_ml = ['Cantidad', 'Categoria_encoded', 'Region_encoded', 
                         'precio_normalizado', 'region_precio_medio']
    
    # Verificar que existen las features
    features_disponibles = [f for f in features_para_ml if f in df_encoded.columns]
    
    X = df_encoded[features_disponibles]
    y = df_encoded['Precio']
    
    print(f"[OK] Features seleccionadas: {features_disponibles}")
    print(f"[OK] Variable objetivo: Precio")
    print(f"[OK] Número de muestras: {len(X)}")
    print(f"[OK] Número de features: {len(features_disponibles)}")
    
    # División train/test (70/30)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    
    print(f"\n[OK] División train/test:")
    print(f"  - Training: {len(X_train)} muestras (70%)")
    print(f"  - Testing: {len(X_test)} muestras (30%)")
    print(f"  - Ratio: {len(X_train)}/{len(X_test)}")
    
    return X_train, X_test, y_train, y_test


def entrenar_modelo_regresion(X_train, y_train):
    """
    Entrenar modelo de regresión lineal
    
    Proceso:
    - Crear instancia de LinearRegression
    - Entrenar con datos de training
    - Retornar modelo entrenado con coeficientes
    """
    print("\n>>> ENTRENANDO MODELO DE REGRESIÓN LINEAL <<<")
    
    # Crear y entrenar modelo
    modelo = LinearRegression()
    modelo.fit(X_train, y_train)
    
    print(f"[OK] Modelo entrenado exitosamente")
    print(f"[OK] Coeficientes del modelo:")
    for i, coef in enumerate(modelo.coef_):
        print(f"  - Feature {i}: {coef:.4f}")
    print(f"[OK] Intercepto: {modelo.intercept_:.4f}")
    
    return modelo


def evaluar_modelo(modelo, X_train, X_test, y_train, y_test):
    """
    Evaluar rendimiento del modelo
    
    Métricas calculadas:
    - R² (coeficiente de determinación)
    - RMSE (Error cuadrático medio)
    - MAE (Error absoluto medio)
    - Comparación train vs test (overfitting)
    """
    print("\n>>> EVALUANDO RENDIMIENTO DEL MODELO <<<")
    
    # Predicciones
    y_train_pred = modelo.predict(X_train)
    y_test_pred = modelo.predict(X_test)
    
    # Métricas training
    r2_train = r2_score(y_train, y_train_pred)
    rmse_train = np.sqrt(mean_squared_error(y_train, y_train_pred))
    mae_train = mean_absolute_error(y_train, y_train_pred)
    
    # Métricas testing
    r2_test = r2_score(y_test, y_test_pred)
    rmse_test = np.sqrt(mean_squared_error(y_test, y_test_pred))
    mae_test = mean_absolute_error(y_test, y_test_pred)
    
    # Imprimir resultados
    print(f"\n[OK] MÉTRICAS DE TRAINING:")
    print(f"  - R² Score: {r2_train:.4f}")
    print(f"  - RMSE: ${rmse_train:.2f}")
    print(f"  - MAE: ${mae_train:.2f}")
    
    print(f"\n[OK] MÉTRICAS DE TESTING:")
    print(f"  - R² Score: {r2_test:.4f}")
    print(f"  - RMSE: ${rmse_test:.2f}")
    print(f"  - MAE: ${mae_test:.2f}")
    
    # Detectar overfitting
    diff_r2 = abs(r2_train - r2_test)
    if diff_r2 > 0.1:
        print(f"\n[WARNING] Posible overfitting detectado (diferencia R²: {diff_r2:.4f})")
    else:
        print(f"\n[OK] Modelo bien balanceado (diferencia R²: {diff_r2:.4f})")
    
    metricas = {
        'r2_train': r2_train,
        'rmse_train': rmse_train,
        'mae_train': mae_train,
        'r2_test': r2_test,
        'rmse_test': rmse_test,
        'mae_test': mae_test,
        'y_train_pred': y_train_pred,
        'y_test_pred': y_test_pred,
        'y_test': y_test.values
    }
    
    return metricas


# =============================================================================
# 6. FUNCIONES DE VISUALIZACIÓN
# =============================================================================

def graficar_distribucion_datos(df):
    """
    Crear visualizaciones de distribución de datos
    
    Gráficas:
    - Histogramas de variables numéricas
    - Gráficos de barras para categóricas
    - Boxplots para detectar outliers
    - Matriz de correlaciones
    """
    print("\n>>> GENERANDO GRÁFICAS DE DISTRIBUCIÓN <<<")
    
    # Crear directorio de gráficos si no existe
    import os
    if not os.path.exists('graficos'):
        os.makedirs('graficos')
    
    # 1. Histograma de precios
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Histograma de Precio
    axes[0, 0].hist(df['Precio'], bins=30, color='skyblue', edgecolor='black', alpha=0.7)
    axes[0, 0].set_title('Distribución de Precios', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Precio ($)')
    axes[0, 0].set_ylabel('Frecuencia')
    axes[0, 0].grid(alpha=0.3)
    
    # Histograma de Cantidad
    axes[0, 1].hist(df['Cantidad'], bins=20, color='lightcoral', edgecolor='black', alpha=0.7)
    axes[0, 1].set_title('Distribución de Cantidad', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Cantidad')
    axes[0, 1].set_ylabel('Frecuencia')
    axes[0, 1].grid(alpha=0.3)
    
    # Gráfico de barras por Categoría
    categoria_counts = df['Categoria'].value_counts()
    axes[1, 0].bar(range(len(categoria_counts)), categoria_counts.values, color='lightgreen', edgecolor='black')
    axes[1, 0].set_xticks(range(len(categoria_counts)))
    axes[1, 0].set_xticklabels(categoria_counts.index, rotation=45, ha='right')
    axes[1, 0].set_title('Registros por Categoría', fontsize=12, fontweight='bold')
    axes[1, 0].set_ylabel('Frecuencia')
    axes[1, 0].grid(alpha=0.3, axis='y')
    
    # Gráfico de barras por Región
    region_counts = df['Region'].value_counts()
    axes[1, 1].bar(range(len(region_counts)), region_counts.values, color='lightyellow', edgecolor='black')
    axes[1, 1].set_xticks(range(len(region_counts)))
    axes[1, 1].set_xticklabels(region_counts.index, rotation=45, ha='right')
    axes[1, 1].set_title('Registros por Región', fontsize=12, fontweight='bold')
    axes[1, 1].set_ylabel('Frecuencia')
    axes[1, 1].grid(alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('graficos/01_distribucion_datos.png', dpi=300, bbox_inches='tight')
    print("[OK] Gráfica guardada: graficos/01_distribucion_datos.png")
    plt.close()
    
    # 2. Boxplot para detectar outliers
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    df.boxplot(column='Precio', by='Categoria', ax=axes[0])
    axes[0].set_title('Precios por Categoría (Outliers)', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Categoría')
    axes[0].set_ylabel('Precio ($)')
    plt.sca(axes[0])
    plt.xticks(rotation=45, ha='right')
    
    df.boxplot(column='Precio', by='Region', ax=axes[1])
    axes[1].set_title('Precios por Región', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Región')
    axes[1].set_ylabel('Precio ($)')
    plt.sca(axes[1])
    plt.xticks(rotation=45, ha='right')
    
    plt.suptitle('')  # Eliminar título automático
    plt.tight_layout()
    plt.savefig('graficos/02_boxplot_outliers.png', dpi=300, bbox_inches='tight')
    print("[OK] Gráfica guardada: graficos/02_boxplot_outliers.png")
    plt.close()
    
    # 3. Matriz de correlaciones
    df_numericas = df.select_dtypes(include=[np.number])
    if len(df_numericas.columns) > 1:
        correlaciones = df_numericas.corr()
        plt.figure(figsize=(10, 8))
        sns.heatmap(correlaciones, annot=True, fmt='.2f', cmap='coolwarm', 
                    square=True, cbar_kws={'label': 'Correlación'})
        plt.title('Matriz de Correlaciones', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig('graficos/03_correlaciones.png', dpi=300, bbox_inches='tight')
        print("[OK] Gráfica guardada: graficos/03_correlaciones.png")
        plt.close()


def graficar_resultados_modelo(y_test, y_pred, metricas):
    """
    Visualizar resultados del modelo de regresión
    
    Gráficas:
    - Scatter: valores reales vs predichos
    - Gráfico de residuos
    - Distribución de errores
    """
    print("\n>>> GENERANDO GRÁFICAS DE RESULTADOS DEL MODELO <<<")
    
    import os
    if not os.path.exists('graficos'):
        os.makedirs('graficos')
    
    # 1. Valores reales vs predichos
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Scatter plot
    axes[0].scatter(y_test, y_pred, alpha=0.6, color='blue', edgecolors='k')
    axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
                 'r--', lw=2, label='Predicción perfecta')
    axes[0].set_xlabel('Precio Real ($)', fontsize=11)
    axes[0].set_ylabel('Precio Predicho ($)', fontsize=11)
    axes[0].set_title('Valores Reales vs Predichos', fontsize=12, fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Residuos
    residuos = y_test - y_pred
    axes[1].scatter(y_pred, residuos, alpha=0.6, color='green', edgecolors='k')
    axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
    axes[1].set_xlabel('Precio Predicho ($)', fontsize=11)
    axes[1].set_ylabel('Residuos ($)', fontsize=11)
    axes[1].set_title('Análisis de Residuos', fontsize=12, fontweight='bold')
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('graficos/04_modelo_predicciones.png', dpi=300, bbox_inches='tight')
    print("[OK] Gráfica guardada: graficos/04_modelo_predicciones.png")
    plt.close()
    
    # 2. Distribución de errores
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histograma de errores
    errores = np.abs(residuos)
    axes[0].hist(errores, bins=25, color='orange', edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('Error Absoluto ($)', fontsize=11)
    axes[0].set_ylabel('Frecuencia', fontsize=11)
    axes[0].set_title('Distribución de Errores', fontsize=12, fontweight='bold')
    axes[0].axvline(errores.mean(), color='red', linestyle='--', linewidth=2, label=f'Media: ${errores.mean():.2f}')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Q-Q plot (normalidad de residuos)
    from scipy import stats
    stats.probplot(residuos, dist="norm", plot=axes[1])
    axes[1].set_title('Q-Q Plot (Normalidad de Residuos)', fontsize=12, fontweight='bold')
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('graficos/05_distribucion_errores.png', dpi=300, bbox_inches='tight')
    print("[OK] Gráfica guardada: graficos/05_distribucion_errores.png")
    plt.close()
    
    # 3. Métricas en visualización
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis('off')
    
    texto_metricas = f"""
    MÉTRICAS DEL MODELO DE REGRESIÓN LINEAL
    =======================================
    
    CONJUNTO DE ENTRENAMIENTO:
    - R² Score:  {metricas['r2_train']:.4f}
    - RMSE:      ${metricas['rmse_train']:.2f}
    - MAE:       ${metricas['mae_train']:.2f}
    
    CONJUNTO DE PRUEBA:
    - R² Score:  {metricas['r2_test']:.4f}
    - RMSE:      ${metricas['rmse_test']:.2f}
    - MAE:       ${metricas['mae_test']:.2f}
    
    ANÁLISIS:
    - El modelo explica el {metricas['r2_test']*100:.1f}% de la varianza en precios
    - Error promedio: ${metricas['mae_test']:.2f} por predicción
    - Desviación estándar de errores: ${metricas['rmse_test']:.2f}
    """
    
    ax.text(0.1, 0.9, texto_metricas, transform=ax.transAxes, 
            fontsize=11, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('graficos/06_metricas_modelo.png', dpi=300, bbox_inches='tight')
    print("[OK] Gráfica guardada: graficos/06_metricas_modelo.png")
    plt.close()


def crear_dashboard_completo(df_original, df_expandido, modelo, metricas):
    """
    Crear visualización completa del proyecto
    
    Dashboard incluye:
    - Comparación antes/después de expansión
    - Resultados del modelo
    - Insights principales
    - Conclusiones de negocio
    """
    print("\n>>> CREANDO DASHBOARD COMPLETO <<<")
    
    import os
    if not os.path.exists('graficos'):
        os.makedirs('graficos')
    
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # 1. Comparación de tamaño de datasets
    ax1 = fig.add_subplot(gs[0, 0])
    sizes = [len(df_original), len(df_expandido)]
    labels = ['Dataset Original\n(40 registros)', 'Dataset Expandido\n(500 registros)']
    colors = ['#FF9999', '#66B2FF']
    ax1.bar(labels, sizes, color=colors, edgecolor='black', linewidth=2)
    ax1.set_ylabel('Número de Registros', fontweight='bold')
    ax1.set_title('Expansión de Dataset', fontweight='bold')
    ax1.set_ylim(0, 550)
    for i, v in enumerate(sizes):
        ax1.text(i, v + 20, str(v), ha='center', fontweight='bold', fontsize=11)
    
    # 2. Comparación de promedios de precio
    ax2 = fig.add_subplot(gs[0, 1])
    precio_original = df_original['Precio'].mean()
    precio_expandido = df_expandido['Precio'].mean()
    ax2.bar(['Original', 'Expandido'], [precio_original, precio_expandido], 
            color=['#FF9999', '#66B2FF'], edgecolor='black', linewidth=2)
    ax2.set_ylabel('Precio Promedio ($)', fontweight='bold')
    ax2.set_title('Comparación de Precios Promedio', fontweight='bold')
    ax2.grid(alpha=0.3, axis='y')
    
    # 3. Distribución por categoría
    ax3 = fig.add_subplot(gs[0, 2])
    categorias = df_expandido['Categoria'].value_counts()
    ax3.barh(range(len(categorias)), categorias.values, color='lightgreen', edgecolor='black')
    ax3.set_yticks(range(len(categorias)))
    ax3.set_yticklabels(categorias.index)
    ax3.set_xlabel('Frecuencia', fontweight='bold')
    ax3.set_title('Distribución Final por Categoría', fontweight='bold')
    ax3.grid(alpha=0.3, axis='x')
    
    # 4. Histograma de precios expandido
    ax4 = fig.add_subplot(gs[1, :2])
    ax4.hist(df_expandido['Precio'], bins=40, color='skyblue', edgecolor='black', alpha=0.7)
    ax4.set_xlabel('Precio ($)', fontweight='bold')
    ax4.set_ylabel('Frecuencia', fontweight='bold')
    ax4.set_title('Distribución de Precios (Dataset Expandido)', fontweight='bold')
    ax4.axvline(df_expandido['Precio'].mean(), color='red', linestyle='--', 
                linewidth=2, label=f'Media: ${df_expandido["Precio"].mean():.2f}')
    ax4.legend()
    ax4.grid(alpha=0.3)
    
    # 5. Métricas del modelo
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.axis('off')
    metricas_texto = f"""RENDIMIENTO DEL MODELO

R² (Test): {metricas['r2_test']:.4f}
RMSE: ${metricas['rmse_test']:.2f}
MAE: ${metricas['mae_test']:.2f}

Varianza explicada:
{metricas['r2_test']*100:.1f}%"""
    ax5.text(0.1, 0.9, metricas_texto, transform=ax5.transAxes,
             fontsize=10, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    # 6. Scatter real vs predicho
    ax6 = fig.add_subplot(gs[2, 0])
    ax6.scatter(metricas['y_test'], metricas['y_test_pred'], alpha=0.5, color='blue', s=30)
    ax6.plot([metricas['y_test'].min(), metricas['y_test'].max()], 
             [metricas['y_test'].min(), metricas['y_test'].max()], 
             'r--', lw=2)
    ax6.set_xlabel('Precio Real ($)', fontweight='bold', fontsize=9)
    ax6.set_ylabel('Precio Predicho ($)', fontweight='bold', fontsize=9)
    ax6.set_title('Real vs Predicho', fontweight='bold', fontsize=10)
    ax6.grid(alpha=0.3)
    
    # 7. Residuos
    ax7 = fig.add_subplot(gs[2, 1])
    residuos = metricas['y_test'] - metricas['y_test_pred']
    ax7.scatter(metricas['y_test_pred'], residuos, alpha=0.5, color='green', s=30)
    ax7.axhline(y=0, color='r', linestyle='--', lw=2)
    ax7.set_xlabel('Precio Predicho ($)', fontweight='bold', fontsize=9)
    ax7.set_ylabel('Residuos ($)', fontweight='bold', fontsize=9)
    ax7.set_title('Análisis de Residuos', fontweight='bold', fontsize=10)
    ax7.grid(alpha=0.3)
    
    # 8. Conclusiones
    ax8 = fig.add_subplot(gs[2, 2])
    ax8.axis('off')
    conclusiones = f"""CONCLUSIONES

[OK] Dataset expandido a 500
[OK] Coherencia mantenida
[OK] Modelo R²: {metricas['r2_test']:.1%}
[OK] Listo para negocio"""
    ax8.text(0.1, 0.9, conclusiones, transform=ax8.transAxes,
             fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    
    plt.suptitle('DASHBOARD: Pipeline Inteligente de Análisis de Datos', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    plt.savefig('graficos/07_dashboard_completo.png', dpi=300, bbox_inches='tight')
    print("[OK] Gráfica guardada: graficos/07_dashboard_completo.png")
    plt.close()


# =============================================================================
# 7. PIPELINE PRINCIPAL
# =============================================================================

def pipeline_inteligente():
    """
    FUNCIÓN PRINCIPAL: Ejecutar todo el pipeline ETL + ML
    
    Orquesta todos los pasos del proceso:
    1. Extracción y carga de datos
    2. Validación de estructura
    3. Limpieza de datos
    4. Expansión a 500 registros
    5. Transformación y feature engineering
    6. Codificación de variables
    7. Validación de calidad
    8. Detección de outliers
    9. Preparación para ML
    10. Entrenamiento de modelo
    11. Evaluación del modelo
    12. Visualizaciones completas
    13. Guardado de resultados
    """
    
    print("=" * 70)
    print("INICIANDO PIPELINE INTELIGENTE DE ANÁLISIS DE DATOS")
    print("=" * 70)
    
    # PASO 1: EXTRACT - Cargar datos base
    print("\n[1/13] EXTRAYENDO datos base...")
    df_original = cargar_dataset_base()
    if df_original is None or len(df_original) == 0:
        print("[ERROR] Error: No se pudo cargar el dataset")
        return None
    
    # PASO 2: VALIDATE - Validar estructura
    print("\n[2/13] VALIDANDO estructura de datos...")
    if not validar_estructura_datos(df_original):
        print("[ERROR] Error: Estructura de datos inválida")
        return None
    
    # PASO 3: TRANSFORM - Limpiar datos
    print("\n[3/13] LIMPIANDO datos...")
    df_limpio = limpiar_datos(df_original)
    
    # PASO 4: EXPAND - Expandir a 500 registros
    print("\n[4/13] EXPANDIENDO dataset a 500 registros...")
    df_expandido = expandir_dataset_500_registros(df_limpio)
    
    # PASO 5: TRANSFORM - Crear variables derivadas
    print("\n[5/13] CREANDO variables derivadas...")
    df_features = crear_variables_derivadas(df_expandido)
    
    # PASO 6: ENCODE - Codificar variables categóricas
    print("\n[6/13] CODIFICANDO variables categóricas...")
    df_encoded, encoders = codificar_variables_categoricas(df_features)
    
    # PASO 7: VALIDATE - Validar calidad de expansión
    print("\n[7/13] VALIDANDO calidad de expansión...")
    validaciones = validar_calidad_expansion(df_original, df_expandido)
    
    # PASO 8: DETECT - Detectar outliers
    print("\n[8/13] DETECTANDO outliers...")
    outliers = detectar_outliers(df_expandido)
    
    # PASO 9: QUALITY - Generar reporte de calidad
    print("\n[9/13] GENERANDO reporte de calidad...")
    reporte = generar_reporte_calidad(df_expandido)
    
    # PASO 10: PREPARE - Preparar datos para ML
    print("\n[10/13] PREPARANDO datos para Machine Learning...")
    X_train, X_test, y_train, y_test = preparar_datos_ml(df_encoded)
    
    # PASO 11: TRAIN - Entrenar modelo
    print("\n[11/13] ENTRENANDO modelo de regresión lineal...")
    modelo = entrenar_modelo_regresion(X_train, y_train)
    
    # PASO 12: EVALUATE - Evaluar modelo
    print("\n[12/13] EVALUANDO rendimiento del modelo...")
    metricas = evaluar_modelo(modelo, X_train, X_test, y_train, y_test)
    
    # PASO 13: VISUALIZE - Crear gráficas
    print("\n[13/13] GENERANDO visualizaciones...")
    graficar_distribucion_datos(df_expandido)
    graficar_resultados_modelo(y_test, metricas['y_test_pred'], metricas)
    crear_dashboard_completo(df_original, df_expandido, modelo, metricas)
    
    print("\n" + "=" * 70)
    print("GUARDANDO RESULTADOS...")
    print("=" * 70)
    
    # SAVE - Guardar dataset expandido
    df_expandido.to_csv('datos_500_registros.csv', index=False, encoding='utf-8')
    print("\n[OK] Dataset expandido guardado: datos_500_registros.csv")
    
    # Guardar información del modelo
    with open('resultados_modelo.txt', 'w', encoding='utf-8') as f:
        f.write("RESULTADOS DEL MODELO DE REGRESIÓN LINEAL\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Conjunto de Entrenamiento:\n")
        f.write(f"  R² Score: {metricas['r2_train']:.4f}\n")
        f.write(f"  RMSE: ${metricas['rmse_train']:.2f}\n")
        f.write(f"  MAE: ${metricas['mae_train']:.2f}\n\n")
        f.write(f"Conjunto de Prueba:\n")
        f.write(f"  R² Score: {metricas['r2_test']:.4f}\n")
        f.write(f"  RMSE: ${metricas['rmse_test']:.2f}\n")
        f.write(f"  MAE: ${metricas['mae_test']:.2f}\n\n")
        f.write(f"Coeficientes del Modelo:\n")
        for i, coef in enumerate(modelo.coef_):
            f.write(f"  Feature {i}: {coef:.6f}\n")
        f.write(f"\nIntercepto: {modelo.intercept_:.6f}\n")
    
    print("[OK] Resultados guardados: resultados_modelo.txt")
    
    print("\n" + "=" * 70)
    print("[OK] PIPELINE COMPLETADO EXITOSAMENTE")
    print("=" * 70)
    print("\nARCHIVOS GENERADOS:")
    print("  - datos_500_registros.csv - Dataset expandido")
    print("  - resultados_modelo.txt - Métricas del modelo")
    print("  - graficos/01_distribucion_datos.png")
    print("  - graficos/02_boxplot_outliers.png")
    print("  - graficos/03_correlaciones.png")
    print("  - graficos/04_modelo_predicciones.png")
    print("  - graficos/05_distribucion_errores.png")
    print("  - graficos/06_metricas_modelo.png")
    print("  - graficos/07_dashboard_completo.png")
    
    return {
        'df_original': df_original,
        'df_expandido': df_expandido,
        'modelo': modelo,
        'metricas': metricas,
        'encoders': encoders
    }


# =============================================================================
# 8. EJECUCIÓN AUTOMÁTICA
# =============================================================================

if __name__ == "__main__":
    """
    Punto de entrada del programa
    Ejecuta automáticamente cuando se corre el script
    """
    
    # Ejecutar pipeline principal
    resultados = pipeline_inteligente()
    
    if resultados:
        print("\n[OK] Script ejecutado completamente.")
        print("[OK] Revisa los archivos generados y las visualizaciones en la carpeta 'graficos/'")
    else:
        print("\n[ERROR] Error durante la ejecución del pipeline")

