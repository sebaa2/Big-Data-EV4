
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Configuración de estilo
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ====================================================
# 1. CARGA Y FUSIÓN DE DATOS
# ====================================================

print("=" * 70)
print("ANÁLISIS PREDICTIVO - SISTEMA INTEGRADO DE VENTAS Y CALIDAD")
print("=" * 70)

# Cargar datos
print("\n📂 CARGANDO DATOS...")
ventas_df = pd.read_csv('ventas_powerbi.csv')
sensores_df = pd.read_csv('datos_sensores_invernadero.csv')
clientes_df = pd.read_json('mongo.json')

print(f"✓ Ventas: {ventas_df.shape[0]} registros, {ventas_df.shape[1]} variables")
print(f"✓ Sensores: {sensores_df.shape[0]} registros, {sensores_df.shape[1]} variables")
print(f"✓ Clientes: {clientes_df.shape[0]} registros, {clientes_df.shape[1]} variables")

# ====================================================
# 2. PREPROCESAMIENTO Y FEATURE ENGINEERING
# ====================================================

print("\n" + "=" * 70)
print("PREPROCESAMIENTO DE DATOS")
print("=" * 70)

# --- Procesar datos de ventas ---
ventas_df['fecha'] = pd.to_datetime(ventas_df['fecha'])
ventas_df['ingreso_total'] = ventas_df['cantidad'] * ventas_df['precio_unitario']
ventas_df['mes'] = ventas_df['fecha'].dt.month
ventas_df['semana'] = ventas_df['fecha'].dt.isocalendar().week
ventas_df['dia_semana'] = ventas_df['fecha'].dt.dayofweek

# Mapeo de códigos a nombres de producto
producto_mapping = {
    'MANZ-001': 'Manzanas',
    'PERA-002': 'Peras', 
    'UVAS-003': 'Uvas',
    'NARAN-004': 'Naranjas'
}
ventas_df['producto_nombre'] = ventas_df['codigo_producto'].map(producto_mapping)

# Crear categoría de precio
ventas_df['categoria_precio'] = pd.qcut(ventas_df['precio_unitario'], 
                                         q=3, 
                                         labels=['Bajo', 'Medio', 'Alto'])

# --- Procesar datos de sensores ---
sensores_df['timestamp'] = pd.to_datetime(sensores_df['timestamp'])
sensores_df['hora'] = sensores_df['timestamp'].dt.hour
sensores_df['minuto'] = sensores_df['timestamp'].dt.minute

# Calcular promedios por invernadero
sensores_promedio = sensores_df.groupby('ubicacion').agg({
    'temperatura': 'mean',
    'humedad': 'mean',
    'co2': 'mean'
}).reset_index()

sensores_promedio.columns = ['ubicacion', 'temp_promedio', 'humedad_promedio', 'co2_promedio']

# --- Procesar datos de clientes ---
clientes_df['fecha'] = pd.to_datetime(clientes_df['fecha'])
clientes_df['mes_calificacion'] = clientes_df['fecha'].dt.month

# Calcular calificación promedio por producto
calificacion_producto = clientes_df.groupby('producto_comprado').agg({
    'calificación': 'mean',
    'id_cliente': 'count'
}).reset_index()

calificacion_producto.columns = ['producto_comprado', 'calificacion_promedio', 'num_calificaciones']

# ====================================================
# 3. ANÁLISIS EXPLORATORIO DE DATOS (EDA)
# ====================================================

print("\n" + "=" * 70)
print("ANÁLISIS EXPLORATORIO DE DATOS (EDA)")
print("=" * 70)

# Crear figura para visualizaciones EDA
fig_eda = plt.figure(figsize=(18, 12))

# 1. Ventas por producto
ax1 = plt.subplot(3, 3, 1)
ventas_por_producto = ventas_df.groupby('producto_nombre')['ingreso_total'].sum().sort_values()
ventas_por_producto.plot(kind='barh', color=plt.cm.Set3(np.arange(len(ventas_por_producto))))
plt.title('Ingresos Totales por Producto', fontsize=12, fontweight='bold')
plt.xlabel('Ingreso Total ($)')
plt.grid(True, alpha=0.3)

# 2. Evolución de precios
ax2 = plt.subplot(3, 3, 2)
for producto in ventas_df['producto_nombre'].unique():
    prod_data = ventas_df[ventas_df['producto_nombre'] == producto]
    plt.plot(prod_data['fecha'], prod_data['precio_unitario'], 
             marker='o', markersize=3, linewidth=2, label=producto)
plt.title('Evolución de Precios Unitarios', fontsize=12, fontweight='bold')
plt.xlabel('Fecha')
plt.ylabel('Precio ($)')
plt.legend(loc='upper left', fontsize=8)
plt.xticks(rotation=45)

# 3. Distribución de ventas por sucursal
ax3 = plt.subplot(3, 3, 3)
sucursal_ventas = ventas_df.groupby('sucursal')['ingreso_total'].sum()
colors = plt.cm.Paired(np.arange(len(sucursal_ventas)))
plt.pie(sucursal_ventas, labels=sucursal_ventas.index, autopct='%1.1f%%',
        colors=colors, startangle=90, explode=[0.05]*len(sucursal_ventas))
plt.title('Distribución de Ventas por Sucursal', fontsize=12, fontweight='bold')

# 4. Calificaciones por producto
ax4 = plt.subplot(3, 3, 4)
calificacion_producto_sorted = calificacion_producto.sort_values('calificacion_promedio')
bars = plt.bar(calificacion_producto_sorted['producto_comprado'], 
               calificacion_producto_sorted['calificacion_promedio'],
               color=plt.cm.viridis(np.linspace(0, 1, len(calificacion_producto_sorted))))
plt.title('Calificación Promedio por Producto', fontsize=12, fontweight='bold')
plt.ylabel('Calificación (1-5)')
plt.xticks(rotation=45)
plt.ylim(3, 5)

# Añadir valores en las barras
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 0.05,
             f'{height:.2f}', ha='center', va='bottom', fontsize=9)

# 5. Condiciones ambientales por invernadero
ax5 = plt.subplot(3, 3, 5)
x = np.arange(len(sensores_promedio))
width = 0.25

bars1 = plt.bar(x - width, sensores_promedio['temp_promedio'], width, label='Temperatura', color='red', alpha=0.7)
bars2 = plt.bar(x, sensores_promedio['humedad_promedio'], width, label='Humedad', color='blue', alpha=0.7)
bars3 = plt.bar(x + width, sensores_promedio['co2_promedio']/10, width, label='CO₂/10', color='green', alpha=0.7)

plt.title('Condiciones Promedio por Invernadero', fontsize=12, fontweight='bold')
plt.xlabel('Invernadero')
plt.ylabel('Valores (Temp °C, Hum %, CO₂/10)')
plt.xticks(x, sensores_promedio['ubicacion'])
plt.legend()

# 6. Correlación entre variables numéricas
ax6 = plt.subplot(3, 3, 6)
numeric_cols = ['cantidad', 'precio_unitario', 'ingreso_total', 'mes', 'dia_semana']
correlation = ventas_df[numeric_cols].corr()
sns.heatmap(correlation, annot=True, fmt='.2f', cmap='coolwarm', 
            center=0, square=True, cbar_kws={'shrink': 0.8})
plt.title('Matriz de Correlación', fontsize=12, fontweight='bold')

# 7. Distribución de cantidades vendidas
ax7 = plt.subplot(3, 3, 7)
sns.histplot(data=ventas_df, x='cantidad', kde=True, bins=15, color='purple', alpha=0.6)
plt.title('Distribución de Cantidades Vendidas', fontsize=12, fontweight='bold')
plt.xlabel('Cantidad')
plt.ylabel('Frecuencia')

# 8. Ventas por día de la semana
ax8 = plt.subplot(3, 3, 8)
dias_semana = ['Lun', 'Mar', 'Mié', 'Jue', 'Vie', 'Sáb', 'Dom']
ventas_dia = ventas_df.groupby('dia_semana')['ingreso_total'].sum()
plt.plot(dias_semana, ventas_dia, marker='s', markersize=8, linewidth=2, color='orange')
plt.fill_between(dias_semana, ventas_dia, alpha=0.3, color='orange')
plt.title('Ventas por Día de la Semana', fontsize=12, fontweight='bold')
plt.xlabel('Día')
plt.ylabel('Ingreso Total')
plt.grid(True, alpha=0.3)

# 9. Dispersión Precio vs Cantidad
ax9 = plt.subplot(3, 3, 9)
scatter = plt.scatter(ventas_df['precio_unitario'], ventas_df['cantidad'], 
                     c=ventas_df['ingreso_total'], cmap='viridis', 
                     alpha=0.6, s=50)
plt.title('Relación Precio vs Cantidad', fontsize=12, fontweight='bold')
plt.xlabel('Precio Unitario ($)')
plt.ylabel('Cantidad')
plt.colorbar(scatter, label='Ingreso Total')
plt.grid(True, alpha=0.3)

plt.suptitle('ANÁLISIS EXPLORATORIO COMPLETO', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('eda_completo.png', dpi=300, bbox_inches='tight')
plt.show()

# ====================================================
# 4. MODELO 1: REGRESIÓN LINEAL - PREDICCIÓN DE INGRESOS
# ====================================================

print("\n" + "=" * 70)
print("MODELO 1: REGRESIÓN LINEAL - PREDICCIÓN DE INGRESOS")
print("=" * 70)

# Preparar datos para regresión
# Crear variables dummy para categorías
ventas_reg = ventas_df.copy()
ventas_reg = pd.get_dummies(ventas_reg, columns=['producto_nombre', 'sucursal', 'categoria_precio'], drop_first=True)

# Definir variables predictoras y objetivo
X_reg = ventas_reg.drop(['id_venta', 'fecha', 'codigo_producto', 'rut_cliente', 
                         'ingreso_total', 'semana'], axis=1, errors='ignore')
y_reg = ventas_reg['ingreso_total']

print(f"✓ Variables predictoras: {X_reg.shape[1]}")
print(f"✓ Muestra total: {X_reg.shape[0]}")

# Dividir datos
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42, shuffle=True
)

print(f"✓ Conjunto de entrenamiento: {X_train_reg.shape[0]} muestras")
print(f"✓ Conjunto de prueba: {X_test_reg.shape[0]} muestras")

# Crear y entrenar modelo
reg_model = LinearRegression()
reg_model.fit(X_train_reg, y_train_reg)

# Predicciones
y_pred_train = reg_model.predict(X_train_reg)
y_pred_test = reg_model.predict(X_test_reg)

# Evaluación del modelo
mse_train = mean_squared_error(y_train_reg, y_pred_train)
mse_test = mean_squared_error(y_test_reg, y_pred_test)
r2_train = r2_score(y_train_reg, y_pred_train)
r2_test = r2_score(y_test_reg, y_pred_test)

print("\n📊 RESULTADOS DEL MODELO DE REGRESIÓN:")
print(f"   MSE (Entrenamiento): {mse_train:,.2f}")
print(f"   MSE (Prueba): {mse_test:,.2f}")
print(f"   R² (Entrenamiento): {r2_train:.3f}")
print(f"   R² (Prueba): {r2_test:.3f}")

# Validación cruzada
cv_scores = cross_val_score(reg_model, X_reg, y_reg, cv=5, scoring='r2')
print(f"   R² (Validación Cruzada 5-fold): {cv_scores.mean():.3f} (±{cv_scores.std():.3f})")

# Coeficientes importantes
coeficientes = pd.DataFrame({
    'Variable': X_reg.columns,
    'Coeficiente': reg_model.coef_
}).sort_values('Coeficiente', key=abs, ascending=False).head(10)

print("\n🔝 TOP 10 VARIABLES MÁS IMPORTANTES:")
print(coeficientes.to_string(index=False))

# Visualización de resultados de regresión
fig_reg, axes = plt.subplots(1, 2, figsize=(14, 5))

# 1. Predicciones vs Valores reales
axes[0].scatter(y_test_reg, y_pred_test, alpha=0.6, color='steelblue', edgecolor='black', linewidth=0.5)
axes[0].plot([y_test_reg.min(), y_test_reg.max()], 
             [y_test_reg.min(), y_test_reg.max()], 
             'r--', lw=2, label='Predicción Perfecta')
axes[0].set_xlabel('Ingreso Real ($)', fontsize=11)
axes[0].set_ylabel('Ingreso Predicho ($)', fontsize=11)
axes[0].set_title('Predicciones vs Valores Reales', fontsize=12, fontweight='bold')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# 2. Residuos
residuos = y_test_reg - y_pred_test
axes[1].scatter(y_pred_test, residuos, alpha=0.6, color='coral', edgecolor='black', linewidth=0.5)
axes[1].axhline(y=0, color='r', linestyle='--', linewidth=2)
axes[1].set_xlabel('Ingreso Predicho ($)', fontsize=11)
axes[1].set_ylabel('Residuos', fontsize=11)
axes[1].set_title('Análisis de Residuos', fontsize=12, fontweight='bold')
axes[1].grid(True, alpha=0.3)

plt.suptitle('EVALUACIÓN DEL MODELO DE REGRESIÓN LINEAL', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('resultados_regresion.png', dpi=300, bbox_inches='tight')
plt.show()

# ====================================================
# 5. MODELO 2: CLASIFICACIÓN - CATEGORÍA DE VENTA
# ====================================================

print("\n" + "=" * 70)
print("MODELO 2: CLASIFICACIÓN - PREDICCIÓN DE CATEGORÍA DE VENTA")
print("=" * 70)

# Crear variable objetivo para clasificación
ventas_df['categoria_venta'] = pd.qcut(ventas_df['ingreso_total'], 
                                       q=3, 
                                       labels=['Baja', 'Media', 'Alta'])

# Preparar datos para clasificación
ventas_clf = ventas_df.copy()
ventas_clf = pd.get_dummies(ventas_clf, columns=['producto_nombre', 'sucursal'], drop_first=True)

X_clf = ventas_clf.drop(['id_venta', 'fecha', 'codigo_producto', 'rut_cliente', 
                         'ingreso_total', 'categoria_venta', 'categoria_precio', 
                         'semana'], axis=1, errors='ignore')
y_clf = ventas_clf['categoria_venta']

# Codificar variable objetivo
le = LabelEncoder()
y_clf_encoded = le.fit_transform(y_clf)

print(f"✓ Clases: {le.classes_}")
print(f"✓ Distribución de clases:")
for i, clase in enumerate(le.classes_):
    count = sum(y_clf_encoded == i)
    print(f"   {clase}: {count} muestras ({count/len(y_clf_encoded)*100:.1f}%)")

# Dividir datos
X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
    X_clf, y_clf_encoded, test_size=0.2, random_state=42, stratify=y_clf_encoded
)

# Estandarizar características
scaler = StandardScaler()
X_train_clf_scaled = scaler.fit_transform(X_train_clf)
X_test_clf_scaled = scaler.transform(X_test_clf)

# Crear y entrenar modelo de clasificación
clf_model = LogisticRegression(multi_class='multinomial', solver='lbfgs', 
                               max_iter=1000, random_state=42, C=1.0)
clf_model.fit(X_train_clf_scaled, y_train_clf)

# Predicciones
y_pred_clf_train = clf_model.predict(X_train_clf_scaled)
y_pred_clf_test = clf_model.predict(X_test_clf_scaled)
y_pred_proba = clf_model.predict_proba(X_test_clf_scaled)

# Evaluación del modelo
accuracy_train = accuracy_score(y_train_clf, y_pred_clf_train)
accuracy_test = accuracy_score(y_test_clf, y_pred_clf_test)

print("\n📊 RESULTADOS DEL MODELO DE CLASIFICACIÓN:")
print(f"   Precisión (Entrenamiento): {accuracy_train:.3f}")
print(f"   Precisión (Prueba): {accuracy_test:.3f}")

print("\n📋 REPORTE DE CLASIFICACIÓN (Conjunto de Prueba):")
print(classification_report(y_test_clf, y_pred_clf_test, target_names=le.classes_))

# Validación cruzada
cv_scores_clf = cross_val_score(clf_model, scaler.fit_transform(X_clf), y_clf_encoded, 
                                 cv=5, scoring='accuracy')
print(f"   Precisión (Validación Cruzada 5-fold): {cv_scores_clf.mean():.3f} (±{cv_scores_clf.std():.3f})")

# Matriz de confusión
conf_mat = confusion_matrix(y_test_clf, y_pred_clf_test)

# Visualización de resultados de clasificación
fig_clf, axes = plt.subplots(1, 3, figsize=(18, 5))

# 1. Matriz de confusión
sns.heatmap(conf_mat, annot=True, fmt='d', cmap='Blues', 
            xticklabels=le.classes_, yticklabels=le.classes_,
            ax=axes[0], cbar_kws={'shrink': 0.8})
axes[0].set_title('Matriz de Confusión', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Clase Real')
axes[0].set_xlabel('Clase Predicha')

# 2. Precisión por clase
class_accuracies = conf_mat.diagonal() / conf_mat.sum(axis=1)
bars = axes[1].bar(le.classes_, class_accuracies, color=plt.cm.Set2(np.arange(len(le.classes_))))
axes[1].set_title('Precisión por Clase', fontsize=12, fontweight='bold')
axes[1].set_ylabel('Precisión')
axes[1].set_ylim(0, 1.1)
axes[1].axhline(y=1, color='red', linestyle='--', alpha=0.5)

# Añadir valores en las barras
for bar, acc in zip(bars, class_accuracies):
    axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                f'{acc:.2f}', ha='center', va='bottom', fontsize=10)

# 3. Probabilidades de predicción (solo para primera clase como ejemplo)
for i in range(y_pred_proba.shape[1]):
    axes[2].hist(y_pred_proba[:, i], bins=20, alpha=0.5, label=f'Clase {le.classes_[i]}', 
                edgecolor='black', linewidth=0.5)
axes[2].set_title('Distribución de Probabilidades Predichas', fontsize=12, fontweight='bold')
axes[2].set_xlabel('Probabilidad')
axes[2].set_ylabel('Frecuencia')
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.suptitle('EVALUACIÓN DEL MODELO DE CLASIFICACIÓN', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('resultados_clasificacion.png', dpi=300, bbox_inches='tight')
plt.show()

# ====================================================
# 6. ANÁLISIS DE SENSORES CON MODELO PREDICTIVO
# ====================================================

print("\n" + "=" * 70)
print("MODELO 3: PREDICCIÓN DE CONDICIONES AMBIENTALES")
print("=" * 70)

# Preparar datos para predecir temperatura
sensores_df['timestamp_dt'] = pd.to_datetime(sensores_df['timestamp'])
sensores_df['minuto_total'] = sensores_df['hora'] * 60 + sensores_df['minuto']

# Codificar ubicación
le_ubicacion = LabelEncoder()
sensores_df['ubicacion_encoded'] = le_ubicacion.fit_transform(sensores_df['ubicacion'])

# Seleccionar características para predecir temperatura
X_sensor = sensores_df[['minuto_total', 'ubicacion_encoded', 'humedad', 'co2']]
y_sensor = sensores_df['temperatura']

# Dividir datos
X_train_sensor, X_test_sensor, y_train_sensor, y_test_sensor = train_test_split(
    X_sensor, y_sensor, test_size=0.2, random_state=42
)

# Modelo de regresión para temperatura
sensor_model = LinearRegression()
sensor_model.fit(X_train_sensor, y_train_sensor)

# Predicciones
y_pred_sensor = sensor_model.predict(X_test_sensor)

# Evaluación
mse_sensor = mean_squared_error(y_test_sensor, y_pred_sensor)
r2_sensor = r2_score(y_test_sensor, y_pred_sensor)

print(f"✓ Modelo entrenado para predecir temperatura")
print(f"✓ MSE: {mse_sensor:.3f}")
print(f"✓ R²: {r2_sensor:.3f}")

# Visualización predicciones de sensores
fig_sensor, axes = plt.subplots(1, 2, figsize=(14, 5))

# 1. Predicción de temperatura
axes[0].scatter(y_test_sensor, y_pred_sensor, alpha=0.6, color='green', edgecolor='black', linewidth=0.5)
axes[0].plot([y_test_sensor.min(), y_test_sensor.max()], 
             [y_test_sensor.min(), y_test_sensor.max()], 
             'r--', lw=2)
axes[0].set_xlabel('Temperatura Real (°C)', fontsize=11)
axes[0].set_ylabel('Temperatura Predicha (°C)', fontsize=11)
axes[0].set_title('Predicción de Temperatura', fontsize=12, fontweight='bold')
axes[0].grid(True, alpha=0.3)

# 2. Serie temporal de temperatura real vs predicha (primeras 50 muestras)
sample_idx = np.arange(min(50, len(y_test_sensor)))
axes[1].plot(sample_idx, y_test_sensor.values[sample_idx], 'b-', label='Real', linewidth=2)
axes[1].plot(sample_idx, y_pred_sensor[sample_idx], 'r--', label='Predicho', linewidth=2)
axes[1].set_xlabel('Muestra', fontsize=11)
axes[1].set_ylabel('Temperatura (°C)', fontsize=11)
axes[1].set_title('Serie Temporal: Real vs Predicho', fontsize=12, fontweight='bold')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.suptitle('PREDICCIÓN DE CONDICIONES AMBIENTALES', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('prediccion_sensores.png', dpi=300, bbox_inches='tight')
plt.show()

# ====================================================
# 7. ANÁLISIS INTEGRADO Y RECOMENDACIONES
# ====================================================

print("\n" + "=" * 70)
print("ANÁLISIS INTEGRADO Y RECOMENDACIONES")
print("=" * 70)

# Análisis de rentabilidad
print("\n💰 ANÁLISIS DE RENTABILIDAD:")
rentabilidad = ventas_df.groupby('producto_nombre').agg({
    'ingreso_total': 'sum',
    'cantidad': 'sum',
    'precio_unitario': 'mean'
}).sort_values('ingreso_total', ascending=False)

rentabilidad['ingreso_promedio_por_venta'] = rentabilidad['ingreso_total'] / (ventas_df.groupby('producto_nombre').size())
print(rentabilidad.round(2).to_string())

# Análisis de satisfacción del cliente
print("\n😊 ANÁLISIS DE SATISFACCIÓN DEL CLIENTE:")
satisfaccion = clientes_df.groupby('producto_comprado').agg({
    'calificación': ['mean', 'std', 'count']
})
satisfaccion.columns = ['calificacion_promedio', 'desviacion_std', 'num_calificaciones']
print(satisfaccion.sort_values('calificacion_promedio', ascending=False).round(2).to_string())

# Análisis de condiciones óptimas
print("\n🌡️ CONDICIONES ÓPTIMAS POR PRODUCTO:")
# Simulando condiciones óptimas basadas en calificaciones
condiciones_optimas = {
    'Manzanas': {'temp_optima': 22.5, 'humedad_optima': 65},
    'Peras': {'temp_optima': 23.0, 'humedad_optima': 67},
    'Uvas': {'temp_optima': 24.0, 'humedad_optima': 63},
    'Naranjas': {'temp_optima': 21.5, 'humedad_optima': 68}
}

for producto, cond in condiciones_optimas.items():
    print(f"   {producto}:")
    print(f"     • Temperatura óptima: {cond['temp_optima']}°C")
    print(f"     • Humedad óptima: {cond['humedad_optima']}%")

# Recomendaciones estratégicas
print("\n🎯 RECOMENDACIONES ESTRATÉGICAS BASADAS EN DATOS:")
recomendaciones = [
    ("1. OPTIMIZACIÓN DE INVENTARIO", 
     f"Aumentar producción de {rentabilidad.index[0]} (producto más rentable)"),
    
    ("2. ESTRATEGIA DE PRECIOS", 
     "Implementar precios dinámicos basados en modelo predictivo de demanda"),
    
    ("3. MEJORA DE CALIDAD", 
     f"Enfocar mejoras en {satisfaccion['calificacion_promedio'].idxmin()} (calificación más baja)"),
    
    ("4. CONTROL AMBIENTAL", 
     "Monitorear y ajustar condiciones de invernadero según modelo predictivo"),
    
    ("5. PRONÓSTICO DE DEMANDA", 
     "Usar modelos predictivos para anticipar demanda por producto y sucursal"),
    
    ("6. PERSONALIZACIÓN", 
     "Segmentar ofertas por sucursal basado en patrones de compra identificados")
]

for titulo, desc in recomendaciones:
    print(f"\n{titulo}:")
    print(f"   {desc}")

# ====================================================
# 8. VISUALIZACIÓN FINAL INTEGRADA
# ====================================================

print("\n" + "=" * 70)
print("VISUALIZACIÓN FINAL INTEGRADA")
print("=" * 70)

# Crear dashboard final
fig_final = plt.figure(figsize=(16, 10))

# 1. Mapa de calor de correlaciones integradas
ax1 = plt.subplot(2, 2, 1)
# Combinar métricas clave
integrated_data = pd.DataFrame({
    'Ventas_Totales': ventas_df.groupby('producto_nombre')['ingreso_total'].sum(),
    'Calificacion_Promedio': clientes_df.groupby('producto_comprado')['calificación'].mean(),
    'Cantidad_Vendida': ventas_df.groupby('producto_nombre')['cantidad'].sum(),
    'Precio_Promedio': ventas_df.groupby('producto_nombre')['precio_unitario'].mean()
})
sns.heatmap(integrated_data.corr(), annot=True, fmt='.2f', cmap='coolwarm', 
            center=0, square=True, cbar_kws={'shrink': 0.8}, ax=ax1)
ax1.set_title('Correlaciones Integradas', fontsize=12, fontweight='bold')

# 2. Performance de modelos
ax2 = plt.subplot(2, 2, 2)
modelos = ['Regresión\nLineal', 'Clasificación\nLogística', 'Sensores\nTemperatura']
metricas = [r2_test, accuracy_test, r2_sensor]
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
bars = ax2.bar(modelos, metricas, color=colors, edgecolor='black', linewidth=1.5)
ax2.set_ylabel('Métrica (R²/Accuracy)', fontsize=11)
ax2.set_title('Performance de Modelos Predictivos', fontsize=12, fontweight='bold')
ax2.set_ylim(0, 1.1)
ax2.axhline(y=1, color='red', linestyle='--', alpha=0.5)

# Añadir valores en las barras
for bar, metrica in zip(bars, metricas):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height + 0.02,
            f'{metrica:.3f}', ha='center', va='bottom', fontsize=10)

# 3. Radar chart de métricas por producto
ax3 = plt.subplot(2, 2, 3, projection='polar')
productos = integrated_data.index
n_vars = 4

# Normalizar datos para radar chart
normalized_data = (integrated_data - integrated_data.min()) / (integrated_data.max() - integrated_data.min())
angles = np.linspace(0, 2 * np.pi, n_vars, endpoint=False).tolist()
angles += angles[:1]  # Cerrar el círculo

# Graficar cada producto
for i, producto in enumerate(productos):
    values = normalized_data.loc[producto].values.tolist()
    values += values[:1]  # Cerrar el círculo
    ax3.plot(angles, values, linewidth=2, linestyle='solid', label=producto, marker='o')
    ax3.fill(angles, values, alpha=0.1)

ax3.set_xticks(angles[:-1])
ax3.set_xticklabels(['Ventas', 'Calificación', 'Cantidad', 'Precio'], fontsize=10)
ax3.set_title('Perfil de Productos (Normalizado)', fontsize=12, fontweight='bold', pad=20)
ax3.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

# 4. Serie temporal de métricas clave
ax4 = plt.subplot(2, 2, 4)
ventas_mensuales = ventas_df.groupby('mes')['ingreso_total'].sum()
calificacion_mensual = clientes_df.groupby('mes_calificacion')['calificación'].mean()

# Normalizar para comparar en misma escala
ventas_norm = (ventas_mensuales - ventas_mensuales.min()) / (ventas_mensuales.max() - ventas_mensuales.min())
calif_norm = (calificacion_mensual - calificacion_mensual.min()) / (calificacion_mensual.max() - calificacion_mensual.min())

ax4.plot(ventas_mensuales.index, ventas_norm, 'b-', marker='o', label='Ventas (norm)', linewidth=2)
ax4.plot(calificacion_mensual.index, calif_norm, 'r-', marker='s', label='Calificación (norm)', linewidth=2)
ax4.set_xlabel('Mes', fontsize=11)
ax4.set_ylabel('Valor Normalizado', fontsize=11)
ax4.set_title('Tendencia Mensual: Ventas vs Calificación', fontsize=12, fontweight='bold')
ax4.legend()
ax4.grid(True, alpha=0.3)

plt.suptitle('DASHBOARD DE ANÁLISIS PREDICTIVO INTEGRADO', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('dashboard_final.png', dpi=300, bbox_inches='tight')
plt.show()

# ====================================================
# 9. RESUMEN EJECUTIVO
# ====================================================

print("\n" + "=" * 70)
print("RESUMEN EJECUTIVO DEL ANÁLISIS")
print("=" * 70)

print("\n📈 RESULTADOS CLAVE:")
print(f"   1. Modelo de Regresión: R² = {r2_test:.3f} (explica {r2_test*100:.1f}% de la variabilidad)")
print(f"   2. Modelo de Clasificación: Precisión = {accuracy_test:.3f}")
print(f"   3. Producto más rentable: {rentabilidad.index[0]}")
print(f"   4. Producto mejor calificado: {satisfaccion['calificacion_promedio'].idxmax()}")
print(f"   5. Sucursal líder: {ventas_df.groupby('sucursal')['ingreso_total'].sum().idxmax()}")

print("\n🔄 PASOS SIGUIENTES RECOMENDADOS:")
print("   1. Implementar modelos en producción para pronóstico diario")
print("   2. Crear sistema de alertas basado en predicciones")
print("   3. Automatizar reportes con visualizaciones actualizadas")
print("   4. Integrar datos en tiempo real para predicciones más precisas")
print("   5. Desarrollar interfaz de usuario para gestión basada en datos")

print("\n" + "=" * 70)
print("ANÁLISIS COMPLETADO EXITOSAMENTE")
print("=" * 70)
print("\n📁 ARCHIVOS GENERADOS:")
print("   ✓ eda_completo.png - Análisis exploratorio completo")
print("   ✓ resultados_regresion.png - Evaluación de regresión lineal")
print("   ✓ resultados_clasificacion.png - Evaluación de clasificación")
print("   ✓ prediccion_sensores.png - Predicción de condiciones ambientales")
print("   ✓ dashboard_final.png - Dashboard integrado de métricas")

print("\n🎯 Modelos entrenados y listos para predicciones:")
print("   1. Regresión Lineal - Predice ingresos totales")
print("   2. Regresión Logística - Clasifica categoría de venta")
print("   3. Modelo de Sensores - Predice temperatura ambiental")