# Coincidencia de Características en Imágenes Urbanas Día-Noche basado en HE-ESIHE y KAZE

Modificación de [KAZE](https://github.com/pablofdezalc/kaze) (Alcantarilla et al., ECCV 2012) desarrollada como parte de mi trabajo de investigación. Mejora el emparejamiento de características locales en pares de imágenes urbanas **día–noche**.

## Qué se desarrolló

1. **Preprocesamiento de la imagen nocturna**: ecualización de histograma (HE) seguida de ESIHE (*Exposure-based Sub-Image Histogram Equalization*). Opciones: `HE`, `ESIHE`, `HE_ESIHE`.
2. **Función de conductividad compuesta** `CHARBONNIER_G2` en lugar de la función por defecto de KAZE `G2`. También se añadieron otras difusividades (Geman-McClure, `CHARBONNIER_W`).
3. **Descriptor U-SURF**, que evita la estimación de orientación sensible al ruido.
4. **Parámetros por defecto ajustados**: `dthreshold = 0.0001`, `kcontrast_percentile = 0.75`.

## Programas añadidos

| Programa | Función |
|---|---|
| `preprocessing` | Módulo de preprocesamiento de imágenes nocturnas: `HE`, `ESIHE` y `HE_ESIHE` |
| `esihe_test` | Visualiza el efecto de ESIHE sobre una imagen |
| `daynight_match` | Empareja una imagen diurna y una nocturna, con preprocesamiento opcional |
| `kaze_extract` | Exporta keypoints y descriptores por imagen, con preprocesamiento nocturno opcional |

También se añadieron la evaluación contra *ground truth* (precisión, *recall*, repetibilidad, salida CSV), la visualización de inliers/outliers y el script de evaluación Oxford-Mikolajczyk.

## Dataset

Evaluación con **DNIM** (17 secuencias, 1722 imágenes, cámara fija, capturas cada ~30 min durante 24 h).

![DNIM](docs/images/dnim-5.png)

**Dificultades:**
- Cambio de iluminación fuerte y poco uniforme entre día y noche.
- Imágenes nocturnas con poco contraste, poco detalle y ruido.
- Condiciones naturales que degradan la imagen, como niebla o cambios de clima en algunas secuencias.
- Sin correspondencias anotadas: se definió un *ground truth* propio (homografía identidad, distancia < 3 px y razón de escala entre 0.5 y 2.0).

## Resultados

Promedio por par sobre **31 649 pares** día–noche de DNIM. Criterio de correspondencia igual para todas las técnicas: distancia entre centros < 3 px y razón de escalas entre 0.5 y 2.0.

| Técnica | K₁ | K₂ | N_f | N_c | N | Repetibilidad | Precisión | Recall |
|---|---:|---:|---:|---:|---:|:---:|:---:|:---:|
| KAZE | 1568.99 | 1025.76 | 35.34 | 13.42 | 242.43 | 0.1590 | 0.1795 | 0.0348 |
| AKAZE | 1117.12 | 636.68 | 35.19 | 7.39 | 164.37 | 0.1441 | 0.1110 | 0.0256 |
| ORB | 493.70 | 499.02 | 9.08 | 0.69 | 34.88 | 0.0721 | 0.0474 | 0.0103 |
| BRISK | 4084.76 | 2274.07 | 51.91 | 10.66 | 889.43 | 0.2366 | 0.1251 | 0.0091 |
| SIFT | 2099.99 | 1035.83 | 77.76 | 12.79 | 242.02 | 0.1213 | 0.1372 | 0.0482 |
| **Método propuesto** | 1792.16 | 1886.66 | 70.24 | **38.44** | 446.98 | **0.255** | **0.374** | **0.067** |

K₁, K₂: puntos detectados de día y de noche · N_f: correspondencias devueltas · N_c: correspondencias correctas · N: puntos diurnos que reaparecen de noche.

**Conclusión:** el método propuesto obtiene la mayor repetibilidad, precisión y *recall*, con casi el triple de correspondencias correctas que KAZE (38.44 vs 13.42), y mantiene el número de puntos detectados de día y de noche.

### Par de ejemplo

| Técnica | K₁ | K₂ | N_f | N_c | Repetibilidad | Precisión | Recall |
|---|---:|---:|---:|---:|:---:|:---:|:---:|
| KAZE | 2896 | 471 | 21 | 0 | 0.0349 | 0.0000 | 0.0000 |
| AKAZE | 2498 | 216 | 66 | 0 | 0.0188 | 0.0000 | 0.0000 |
| ORB | 500 | 500 | 1 | 0 | 0.0120 | 0.0000 | 0.0000 |
| BRISK | 5446 | 1183 | 43 | 0 | 0.0432 | 0.0000 | 0.0000 |
| SIFT | 6170 | 689 | 108 | 6 | 0.0410 | 0.0556 | 0.0237 |
| KAZE modificado sin preprocesamiento | 2927 | 603 | 40 | 4 | 0.0560 | 0.1000 | 0.0244 |
| **Método propuesto** | 2927 | 2919 | 67 | **38** | **0.2487** | **0.5672** | **0.0522** |

Líneas verdes: correspondencias correctas. Líneas rojas: correspondencias falsas.

| | |
|:---:|:---:|
| **KAZE**<br><img src="docs/images/KAZE_MATCH.png" width="400"> | **AKAZE**<br><img src="docs/images/AKAZE_MATCH.jpg" width="400"> |
| **ORB**<br><img src="docs/images/ORB_MATCH.jpg" width="400"> | **SIFT**<br><img src="docs/images/SIFT_MATCH.jpg" width="400"> |
| **BRISK**<br><img src="docs/images/BRISK_MATCH.jpg" width="400"> | **KAZE modificado sin preprocesamiento**<br><img src="docs/images/matches_color_propuesta_sin_pre.png" width="400"> |

**Método propuesto**

<img src="docs/images/PROPUESTA_MATCHES_VERDES.png" width="600">

## Compilación y uso (Windows)
 
**Entorno probado:** Windows 11, Ryzen 7, 16 GB RAM, RTX 3050 6 GB. KAZE corre en CPU (no se usa GPU).
 
| Herramienta | Versión / detalle |
|---|---|
| Visual Studio 2022 Community | Carga "Desarrollo de escritorio con C++" + MSVC v141 |
| Git | Control de versiones (instalación por defecto) |
| CMake | 4.4.4 (añadido al PATH) |
| OpenCV | 3.4.16 precompilado, extraído en `C:\opencv` |
| PATH de usuario | `C:\opencv\build\x64\vc15\bin` (para que el `.exe` encuentre las DLL de OpenCV) |
 
Verifica el PATH con `where.exe opencv_world3416.dll`.
 
**Compilar** (clonar el repo en una carpeta sin espacios):
 
```powershell
mkdir build; cd build
cmake .. -G "Visual Studio 17 2022" -A x64 "-DOpenCV_DIR=C:/opencv/build/x64/vc15/lib" "-DCMAKE_POLICY_VERSION_MINIMUM=3.5"
cmake --build . --config Release
```
 
Las comillas evitan que PowerShell parta `3.5`, y la ruta `vc15/lib` hace que OpenCV sea reconocido con VS 2022.
 
**Ejemplos** (desde la raíz del repo):
 
```powershell
# KAZE original
.\build\bin\Release\kaze_match.exe .\datasets\DNIM\day4.jpg .\datasets\DNIM\night.jpg
 
# Método propuesto
.\build\bin\Release\daynight_match.exe .\datasets\DNIM\day4.jpg .\datasets\DNIM\night.jpg
 
# Método propuesto sin preprocesamiento
.\build\bin\Release\daynight_match.exe .\datasets\DNIM\day4.jpg .\datasets\DNIM\night.jpg --preprocess none
```

## Créditos

- **KAZE**: P. F. Alcantarilla, A. Bartoli, A. J. Davison, *KAZE Features*, ECCV 2012.
- **ESIHE**: K. Singh, R. Kapoor, *Image Enhancement Using Exposure Based Sub Image Histogram Equalization*, Pattern Recognition Letters, vol. 36, pp. 10–14, 2014. [DOI: 10.1016/j.patrec.2013.08.024](https://doi.org/10.1016/j.patrec.2013.08.024)