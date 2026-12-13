# Fintual Portfolio Optimizer API

Servicio REST en Python (**FastAPI**) para estimar portafolios óptimos a partir de retornos diarios en formato CSV, desarrollado para el ejercicio técnico del equipo de Inversiones de Fintual.

* **Servicio en producción (Render):** https://fintual-portfolio-optimizer-rc86.onrender.com
* **Documentación interactiva (Swagger UI):** https://fintual-portfolio-optimizer-rc86.onrender.com/docs
* **Health check:** https://fintual-portfolio-optimizer-rc86.onrender.com/health

> [!NOTE]
> El servicio corre en el plan gratuito de Render, que suspende la instancia tras 15 minutos de inactividad. La primera solicitud después de un periodo inactivo puede tardar entre 30 y 60 segundos mientras el contenedor inicia. Si ejecutas la API desde `/docs` con la página ya abierta, se mostrará un aviso de espera automáticamente mientras el servidor despierta.

---

## Prueba rápida en línea (Swagger UI)

Para probar el servicio desplegado sin instalar nada localmente, abre la documentación interactiva en https://fintual-portfolio-optimizer-rc86.onrender.com/docs y sigue estos pasos:

* **Paso 1:** Haz clic en el endpoint **`POST /optimize-portfolio`** para desplegarlo y presiona el botón **`Try it out`**.
* **Paso 2:** En el campo **`file`**, selecciona y sube un archivo CSV de retornos diarios (puedes usar [`Dataset/returns.csv`](Dataset/returns.csv) de este repositorio).
* **Paso 3:** Ingresa los parámetros numéricos en escala decimal:
  * **`risk_level`:** volatilidad anualizada máxima permitida (ejemplos con `Dataset/returns.csv`: `1.0` para el ejemplo del enunciado, `0.15` o `0.12` para la frontera eficiente, o `0.05` para comprobar el rechazo `422` por riesgo infactible).
  * **`max_weight`:** peso máximo permitido por activo (ejemplo: `0.15`).
* **Paso 4:** Presiona el botón **`Execute`**. Si la instancia de Render estaba dormida, espera unos segundos mientras aparece el aviso de arranque.
* **Paso 5:** Revisa la sección **Server response**: verás el código HTTP (`200` para portafolio óptimo o `422` si el riesgo solicitado es inferior al mínimo alcanzable) y el JSON resultante con `optimal_portfolio`.

---

## 1. Características principales y tecnologías

### Características implementadas
* **Optimización Mean-Variance (Markowitz)** con matriz de covarianza regularizada mediante **Ledoit-Wolf (2004)** implementada directamente en NumPy.
* **Resolución convexa en dos etapas** (Portafolio de Mínima Varianza Global + maximización de retorno) con gradientes analíticos en `scipy.optimize` (`SLSQP`).
* **Verificación matemática estricta** posterior a la optimización y al redondeo a al menos 8 decimales.
* **Validación explícita de CSV** sin eliminación ni imputación silenciosa de valores faltantes parciales.
* **Taxonomía clara de errores HTTP**, diferenciando archivos inválidos (`400`), parámetros inválidos o riesgo infactible sin *fallback* (`422`) y fallos numéricos del solver (`500`).
* **Suite de 54 pruebas automatizadas** que incluye validación cruzada de Ledoit-Wolf contra `scikit-learn` y pruebas end-to-end sobre [`Dataset/returns.csv`](Dataset/returns.csv).

### Stack tecnológico

| Uso | Tecnologías |
| --- | --- |
| **Runtime** | Python `3.12.6` ([`.python-version`](.python-version)) |
| **API REST y servidor ASGI** | FastAPI, Uvicorn (`uvicorn[standard]`), `python-multipart` |
| **Cómputo numérico y datos** | NumPy, SciPy (`SLSQP`), Pandas |
| **Pruebas y validación cruzada (dev)** | Pytest, HTTPX, `scikit-learn` (`requirements-dev.txt`, no incluido en producción) |
| **Despliegue** | Render ([`render.yaml`](render.yaml)) |

---

## 2. Metodología de optimización

### Formulación matemática (Mean-Variance / Markowitz)

Dado un universo de $N$ activos con vector de retornos medios históricos anualizados $\mu_{\text{anual}} \in \mathbb{R}^N$ y matriz de covarianza regularizada anualizada $\Sigma_{\text{LW, anual}} \in \mathbb{R}^{N \times N}$:

* **Métrica de riesgo:** volatilidad anualizada del portafolio en escala decimal (por ejemplo, `0.15` equivale a 15% anual):

$$
\sigma_p(w) = \sqrt{w^T \Sigma_{\text{LW, anual}} w}
$$

* **Criterio de optimalidad:** maximizar el retorno medio anualizado estimado sujeto a un techo máximo de volatilidad ($\sigma_{\max} =$ `risk_level`), inversión total, restricciones *long-only* y peso máximo por activo ($w_{\max} =$ `max_weight`):

$$
\max_{w \in \mathbb{R}^N} \; w^T \mu_{\text{anual}}
$$

sujeto a:

$$
w^T \Sigma_{\text{LW, anual}} w \le \sigma_{\max}^2, \qquad \sum_{i=1}^{N} w_i = 1, \qquad 0 \le w_i \le w_{\max}
$$

> Esta formulación estima $\mu_{\text{anual}}$ y $\Sigma_{\text{LW, anual}}$ a partir de los retornos históricos entregados; los retornos históricos son un insumo estadístico del modelo y no garantizan resultados futuros.

### Regularización de covarianza: Ledoit-Wolf (2004) en NumPy

La covarianza muestral $S$ en Markowitz clásico es sensible al error de estimación, puede resultar mal condicionada y tiende a producir asignaciones extremas ante cambios pequeños en los datos. Para mitigar este efecto se utiliza el estimador analítico de **Ledoit-Wolf**, que contrae $S$ hacia la identidad escalada $\bar{\sigma}^2 I$, donde $\bar{\sigma}^2 = \frac{1}{N}\mathrm{tr}(S)$:

$$
\Sigma_{\text{LW}} = (1 - \hat{\alpha}) S + \hat{\alpha} \bar{\sigma}^2 I, \qquad \hat{\alpha} \in [0, 1]
$$

* **Sin hiperparámetros manuales:** la intensidad óptima de *shrinkage* $\hat{\alpha}$ se determina de forma analítica a partir de los datos, reduciendo el error cuadrático medio de estimación y garantizando una matriz simétrica y semidefinida positiva.
* **Implementación liviana en NumPy:** implementar la fórmula directamente en NumPy evita instalar `scikit-learn` en el entorno de producción, manteniendo más liviano y rápido el despliegue en Render.
* **Validación cruzada contra `scikit-learn`:** la suite de pruebas compara la implementación en NumPy contra `sklearn.covariance.LedoitWolf(assume_centered=False)`:

| Caso evaluado | Métrica comparada | Resultado |
| --- | --- | --- |
| `Dataset/returns.csv` ($T = 501, N = 12$) | Factor de *shrinkage* $\hat{\alpha}$ (NumPy vs. `scikit-learn`) | `0.0369230420953219` vs. `0.0369230420953219` (diferencia absoluta `0.000e+00`) |
| `Dataset/returns.csv` ($T = 501, N = 12$) | Error máximo absoluto en $\Sigma_{\text{LW}}$ | `0.000e+00` |
| Matrices sintéticas ($T > N$, alta dimensión $N > T$ y $N = 1$) | Consistencia de $\hat{\alpha}$, $\Sigma_{\text{LW}}$ y semidefinición positiva | Validado dentro de tolerancia `rtol=1e-11`, `atol=1e-12` |

### Resolución en dos etapas (`SLSQP`) y verificación matemática

El problema se resuelve con `scipy.optimize.minimize(..., method="SLSQP")` utilizando gradientes analíticos exactos y precisión `float64`:

1. **Etapa 1 — Portafolio de Mínima Varianza Global (GMV):** se minimiza la varianza sujeta a $\sum w_i = 1$ y $0 \le w_i \le w_{\max}$.
   * Si $\sigma_{\text{GMV}} > \sigma_{\max}$, no existe ningún portafolio factible bajo las restricciones dadas. El servicio responde **HTTP 422** informando `min_achievable_risk`, sin realizar un *fallback* silencioso a un portafolio que incumpla el límite de riesgo.
2. **Etapa 2 — Maximización de retorno con *warm start*:** tomando $w_{\text{GMV}}$ como punto inicial factible, se maximiza $w^T \mu_{\text{anual}}$ sujeto a la restricción cuadrática normalizada:

$$
1 - \frac{w^T \Sigma_{\text{LW, anual}} w}{\sigma_{\max}^2} \ge 0
$$

   Formular la restricción en varianza normalizada (en lugar de $\sqrt{\cdot}$) mantiene el gradiente suave, evita singularidades cerca de $\sigma \to 0$ y conserva un buen escalado numérico para cualquier orden de magnitud de `risk_level`.
3. **Verificación post-optimización:** antes de devolver resultados se validan explícitamente la convergencia del solver, finitud de los pesos, $\sum w_i = 1$, límites $[0, w_{\max}]$ y $\sigma_p \le \sigma_{\max}$. Si el solver no converge o falla alguna tolerancia, se responde **HTTP 500** (`optimization_numerical_error`) y nunca **HTTP 422**.
4. **Redondeo seguro ($\ge 8$ decimales):** los pesos finales se redondean a al menos 8 decimales mediante el método acotado de resto mayor (*largest remainder*), reverificando que tras el redondeo se mantengan intactas la suma unitaria, las cotas individuales y el límite de volatilidad.

---

## 3. Supuestos sobre los datos y validación del CSV

* **Frecuencia y anualización (`252` días hábiles/año):** la inspección de [`Dataset/returns.csv`](Dataset/returns.csv) muestra retornos diarios simples en escala decimal correspondientes a días hábiles bursátiles de EE.UU. (lunes a viernes, exactamente **252 observaciones** en el año calendario completo 2024 y **501 observaciones válidas** entre `2023-05-16` y `2025-05-14`). En consecuencia, se anualiza el retorno medio multiplicando por `252`, la covarianza multiplicando por `252` y la volatilidad multiplicando por $\sqrt{252}$.
* **Retornos sin modificaciones:** el servicio utiliza los retornos tal como vienen en el CSV, sin aplicar ajustes por dividendos. No se asume ni verifica automáticamente si los datos de entrada corresponden a retornos totales (*total return*) o retornos de precio (*price return*).
* **Política explícita frente a valores faltantes y datos inválidos:**
  * **Primera fila completamente vacía:** si la primera fila de datos está vacía en todos los activos (artefacto habitual de `pct_change()`, como `2023-05-15` en `Dataset/returns.csv`), se elimina únicamente esa fila inicial, dejando registro en los logs y en los metadatos del cargador (`dropped_leading_empty_row=True`).
  * **Valores faltantes parciales o filas vacías adicionales:** se rechazan explícitamente con **HTTP 400** (`invalid_csv`), indicando los tickers afectados y el número de celdas faltantes. No se eliminan ni imputan datos silenciosamente para evitar sesgar los estimadores de retorno y covarianza.
  * **Otras validaciones:** se rechazan archivos vacíos, mayores a `10 MB`, no UTF-8, con tickers o fechas duplicadas, fechas inválidas, valores no numéricos o infinitos (`inf`/`-inf`) y series con menos de 2 observaciones válidas.

---

## 4. Referencia de la API

### Endpoints disponibles

| Método | Ruta | Descripción |
| --- | --- | --- |
| `POST` | `/optimize-portfolio` | Recibe un CSV de retornos diarios y retorna los pesos óptimos del portafolio. |
| `GET` | `/health` | *Health check* para monitoreo y despliegue (`{"status": "ok"}`). |
| `GET` | `/docs` | Documentación interactiva Swagger UI (incluye aviso automático en caso de *cold start* en Render). |
| `GET` | `/` | Información básica del servicio y rutas disponibles. |

### Parámetros de `POST /optimize-portfolio` (`multipart/form-data`)

| Parámetro | Tipo | Requerido | Descripción y reglas |
| --- | --- | :---: | --- |
| `file` | Archivo CSV | Sí | Retornos diarios por ticker en escala decimal (encabezados = tickers; columna opcional de fecha al inicio). Máximo `10 MB`. |
| `risk_level` | `float` | Sí | Volatilidad anualizada máxima permitida en escala decimal (por ejemplo, `0.15` = 15% anual). Debe ser finito y `> 0`. |
| `max_weight` | `float` | Sí | Peso máximo permitido por activo. Debe cumplir `0 < max_weight <= 1` y `N * max_weight >= 1`. |

### Ejemplos de solicitud y respuesta

**Solicitud (`curl`):**

```bash
curl -X POST http://127.0.0.1:8000/optimize-portfolio \
  -H "Content-Type: multipart/form-data" \
  -F "file=@Dataset/returns.csv" \
  -F "risk_level=1.0" \
  -F "max_weight=0.15"
```

> En Windows PowerShell 5.1, utiliza `curl.exe` en lugar de `curl`, ya que `curl` es un alias de `Invoke-WebRequest`.

**Respuesta exitosa (`200 OK`):**

```json
{
  "optimal_portfolio": {
    "SPY US Equity": 0.1,
    "FTEC US Equity": 0.15,
    "KOMP US Equity": 0.0,
    "QQQM US Equity": 0.15,
    "SOXX US Equity": 0.15,
    "FLCH US Equity": 0.0,
    "VUG US Equity": 0.15,
    "IAUM US Equity": 0.15,
    "FLIN US Equity": 0.0,
    "XLY US Equity": 0.15,
    "BIL US Equity": 0.0,
    "CEMB US Equity": 0.0
  }
}
```

**Ejemplo de respuesta por riesgo infactible (`422 Unprocessable Content`, con `risk_level=0.05` y `max_weight=0.15`):**

```json
{
  "detail": {
    "error": "infeasible_portfolio",
    "message": "No existe un portafolio factible que cumpla risk_level=0.050000 con max_weight=0.150000. La volatilidad anualizada mínima alcanzable bajo estas restricciones es 0.094234.",
    "requested_risk_level": 0.05,
    "min_achievable_risk": 0.09423414,
    "max_weight": 0.15
  }
}
```

### Códigos HTTP y manejo de errores

| Código HTTP | Código interno (`detail.error`) | Motivo |
| --- | --- | --- |
| `200 OK` | — | Portafolio óptimo calculado y verificado matemáticamente. |
| `400 Bad Request` | `invalid_csv` / `file_too_large` | Archivo vacío, mayor a 10 MB, no UTF-8, malformado, con faltantes parciales, filas vacías adicionales, duplicados o valores no numéricos/infinitos. |
| `422 Unprocessable Content` | `invalid_parameters` | `risk_level <= 0`, `max_weight` fuera de `(0, 1]` o `N * max_weight < 1`. |
| `422 Unprocessable Content` | `infeasible_portfolio` | `risk_level` es menor que la volatilidad mínima alcanzable bajo `max_weight` (retorna `min_achievable_risk`). |
| `500 Internal Server Error` | `optimization_numerical_error` | El solver numérico no converge o falla la verificación matemática post-optimización. |

---

## 5. Resultados de referencia con `Dataset/returns.csv`

Resultados obtenidos ejecutando `POST /optimize-portfolio` sobre [`Dataset/returns.csv`](Dataset/returns.csv) (`501` observaciones válidas tras eliminar la fila inicial vacía `2023-05-15`, factor Ledoit-Wolf $\hat{\alpha} = 0.03692304$) con `max_weight = 0.15`:

| `risk_level` | HTTP | Volatilidad anualizada | Retorno anualizado estimado | Suma de pesos | Máximo peso | Comportamiento observado |
| ---: | :---: | ---: | ---: | ---: | ---: | --- |
| `0.05` | `422` | — | — | — | — | Infactible: `min_achievable_risk = 0.09423414` (sin *fallback*). |
| `0.10` | `200` | `10.00%` (`0.100000`) | `15.71%` | `1.00000000` | `0.15` | Frontera conservadora (15% en `BIL`, `CEMB`, `IAUM`, `FLIN`, `VUG`; 13.58% `QQQM`; 11.42% `SPY`). |
| `0.12` | `200` | `12.00%` (`0.120000`) | `18.36%` | `1.00000000` | `0.15` | Frontera intermedia (balance entre renta variable, oro y renta fija). |
| `0.15` | `200` | `15.00%` (`0.150000`) | `21.85%` | `1.00000000` | `0.15` | Mayor exposición a crecimiento/tecnología (`SPY`, `QQQM`, `VUG`, `IAUM`, `FLIN` al 15%; `FTEC` 11.41%; `XLY` 10.63%; `BIL` 2.95%). |
| `1.00` | `200` | `19.67%` (`0.196701`) | `24.69%` | `1.00000000` | `0.15` | Ejemplo del enunciado: techo no activo; converge al máximo retorno permitido por `max_weight = 0.15` (15% en `FTEC`, `QQQM`, `SOXX`, `VUG`, `IAUM`, `XLY` y 10% en `SPY`). |

---

## 6. Arquitectura del proyecto

```text
Fintual_Test/
├── app/
│   ├── main.py                  # Factory FastAPI, configuración de logs y Swagger UI
│   ├── api/
│   │   └── routes.py            # Endpoints HTTP y traducción de excepciones de dominio
│   ├── schemas/
│   │   └── portfolio.py         # Modelos Pydantic de respuesta
│   ├── services/
│   │   ├── data_loader.py       # Parseo y validación estricta de CSV
│   │   └── optimizer.py         # Ledoit-Wolf (NumPy), Markowitz en 2 etapas y verificación
│   └── core/
│       └── exceptions.py        # Jerarquía de excepciones de dominio
├── tests/
│   ├── test_data_loader.py      # Pruebas de carga, faltantes, duplicados y dataset real
│   ├── test_optimizer.py        # Validación Ledoit-Wolf vs scikit-learn, frontera y fallos numéricos
│   └── test_api.py              # Pruebas end-to-end de la API REST
├── Dataset/
│   └── returns.csv              # Dataset provisto (12 ETFs US Equity, 2023-05-15 a 2025-05-14)
├── requirements.txt             # Dependencias de producción
├── requirements-dev.txt         # Dependencias de desarrollo y pruebas
├── render.yaml                  # Blueprint de despliegue en Render
├── .python-version              # Versión de Python (3.12.6)
└── pyproject.toml               # Configuración de pytest
```

### Responsabilidades por módulo

| Módulo | Responsabilidad principal |
| --- | --- |
| [`app/main.py`](app/main.py) | Crea la aplicación FastAPI, configura logging, expone `/` y sirve `/docs` con aviso de *cold start*. |
| [`app/api/routes.py`](app/api/routes.py) | Define `POST /optimize-portfolio` y `GET /health`, controla límite de tamaño de archivo y mapea excepciones de dominio a códigos HTTP. |
| [`app/schemas/portfolio.py`](app/schemas/portfolio.py) | Define el contrato de respuesta JSON (`OptimalPortfolioResponse`, `HealthResponse`). |
| [`app/services/data_loader.py`](app/services/data_loader.py) | Decodifica y valida el CSV, detecta la columna de fecha y aplica la política explícita de valores faltantes. |
| [`app/services/optimizer.py`](app/services/optimizer.py) | Calcula Ledoit-Wolf en NumPy, resuelve GMV + Markowitz con `SLSQP`, verifica restricciones y redondea pesos preservando factibilidad. |
| [`app/core/exceptions.py`](app/core/exceptions.py) | Desacopla los errores de dominio (`InvalidCSVError`, `InvalidParameterError`, `InfeasiblePortfolioError`, `OptimizationNumericalError`) de la capa HTTP. |

---

## 7. Instalación, ejecución local y pruebas

### Requisitos previos
* Python `3.12` (probado con `3.12.6`).

### Instalación desde cero

```bash
# 1. Clonar el repositorio
git clone https://github.com/Felipevegaz-12/Fintual_Test.git
cd Fintual_Test

# 2. Crear y activar el entorno virtual
python -m venv .venv

# En Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# En Linux / macOS:
# source .venv/bin/activate

# 3. Instalar dependencias
pip install --upgrade pip

# Opción A: solo ejecución del servicio (producción)
pip install -r requirements.txt

# Opción B: desarrollo y pruebas (incluye pytest, httpx y scikit-learn)
pip install -r requirements-dev.txt
```

### Ejecución local

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Una vez iniciado, el servicio queda disponible en `http://127.0.0.1:8000` (documentación interactiva en `http://127.0.0.1:8000/docs`).

### Pruebas automatizadas

Con las dependencias de `requirements-dev.txt` instaladas:

```bash
pytest
```

La suite ejecuta **54 pruebas** que verifican:
* Carga y validación estricta de CSV (dataset real, faltantes parciales, filas vacías adicionales, duplicados, valores no numéricos/infinitos y archivos vacíos).
* Equivalencia de Ledoit-Wolf en NumPy frente a `sklearn.covariance.LedoitWolf` en el dataset real y matrices sintéticas.
* Frontera eficiente, monotonicidad de retorno, caso límite `risk_level == min_achievable_risk`, parámetros inválidos y riesgo imposible (`422`).
* Distinción entre fallo numérico del solver o violación de tolerancia (`500`) e infactibilidad real (`422`).
* Comportamiento end-to-end de `POST /optimize-portfolio`, `GET /health`, `GET /` y `GET /docs`.

---

## 8. Despliegue en Render

El despliegue está configurado de forma declarativa mediante [`render.yaml`](render.yaml) y [`.python-version`](.python-version):

* **Build Command:** `pip install --upgrade pip && pip install -r requirements.txt`
* **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
* **Health Check Path:** `/health`
* **Python Version:** `3.12.6`

Para desplegar tu propia instancia en [Render](https://render.com), crea un servicio **Blueprint** (o **Web Service**) conectado al repositorio `Felipevegaz-12/Fintual_Test`.

### Verificación contra el servicio desplegado

```bash
curl -X POST https://fintual-portfolio-optimizer-rc86.onrender.com/optimize-portfolio \
  -H "Content-Type: multipart/form-data" \
  -F "file=@Dataset/returns.csv" \
  -F "risk_level=1.0" \
  -F "max_weight=0.15"
```
