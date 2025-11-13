import scipy.stats as stats
import numpy as np
import pandas as pd

# Datos
A = [4, 5, 6, 5]
B = [6, 7, 8, 7]
C = [5, 4, 6, 5]

datos = A + B + C
grupos = ['A']*len(A) + ['B']*len(B) + ['C']*len(C)

df = pd.DataFrame({'Rendimiento': datos, 'Fertilizante': grupos})

# Calculos basicos
n_grupos = len(set(grupos))
n_total = len(datos)
medias_grupo = df.groupby('Fertilizante')['Rendimiento'].mean()
media_global = df['Rendimiento'].mean()

print("=== ANALISIS DESCRIPTIVO ===")
print(f"Media global: {media_global:.4f}")
print("\nMedias por grupo:")
for grupo, media in medias_grupo.items():
    print(f"  Grupo {grupo}: {media:.4f}")

# Calculo de SSB (Suma de cuadrados entre grupos)
ssb = 0
for grupo in set(grupos):
    n_grupo = len(df[df['Fertilizante'] == grupo])
    media_grupo = medias_grupo[grupo]
    ssb += n_grupo * (media_grupo - media_global)**2

# Calculo de SSW (Suma de cuadrados dentro de grupos)
ssw = 0
for grupo in set(grupos):
    grupo_data = df[df['Fertilizante'] == grupo]['Rendimiento']
    media_grupo = medias_grupo[grupo]
    ssw += sum((x - media_grupo)**2 for x in grupo_data)

# Calculo de SST (Suma de cuadrados total)
sst = ssb + ssw

# Grados de libertad
df_b = n_grupos - 1
df_w = n_total - n_grupos
df_t = n_total - 1

# Cuadrados medios
msb = ssb / df_b
msw = ssw / df_w

# Estadistico F
f_stat = msb / msw

# Valor p
p_value = stats.f.sf(f_stat, df_b, df_w)

print("\n=== CALCULOS ANOVA ===")
print(f"SSB (Entre grupos): {ssb:.4f}")
print(f"SSW (Dentro grupos): {ssw:.4f}")
print(f"SST (Total): {sst:.4f}")
print(f"df entre: {df_b}")
print(f"df dentro: {df_w}")
print(f"MSB: {msb:.4f}")
print(f"MSW: {msw:.4f}")
print(f"Estadistico F: {f_stat:.4f}")
print(f"Valor p: {p_value:.4f}")

# Tabla ANOVA usando scipy
f_stat_scipy, p_value_scipy = stats.f_oneway(A, B, C)
print(f"\n=== VERIFICACION CON SCIPY ===")
print(f"F scipy: {f_stat_scipy:.4f}")
print(f"p-value scipy: {p_value_scipy:.4f}")

# Interpretacion
alpha = 0.05
print(f"\n=== INTERPRETACION (alpha = {alpha}) ===")
if p_value < alpha:
    print("Se rechaza H0: Existen diferencias significativas entre los fertilizantes")
else:
    print("No se rechaza H0: No hay diferencias significativas entre los fertilizantes")
