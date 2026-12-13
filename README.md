# Fintual Portfolio Optimizer API

Servicio REST en Python (FastAPI) para estimar portafolios óptimos a partir de retornos diarios en formato CSV, desarrollado para el ejercicio técnico del equipo de Inversiones de Fintual.

> **URL del servicio desplegado en Render:** `https://fintual-portfolio-optimizer-rc86.onrender.com`  
> Documentación interactiva OpenAPI disponible en `/docs` y *health check* en `/health`.  
> *Nota:* en el plan gratuito de Render el servicio se suspende tras 15 minutos de inactividad, por lo que la primera petición puede tardar 30–60 segundos mientras despierta.

---

## 1. Método de optimización y justificación técnica

### Modelo elegido: Mean-Variance (Markowitz) con covarianza regularizada (Ledoit-Wolf)

* **Métrica de riesgo:** volatilidad anualizada del portafolio ($\sigma_p = \sqrt{w^T \Sigma_{\text{LW}} w}$), expresada en escala decimal (por ejemplo, `0.15` = 15% anual).
* **Criterio de optimalidad:** maximizar el retorno esperado anualizado del portafolio sujeto a un techo máximo de volatilidad (`risk_level`), restricciones *long-only* ($w_i \ge 0$), inversión total ($\sum w_i = 1$) y peso máximo por activo (`max_weight`):

$$\max_{w \in \mathbb{R}^N} \; w^T \mu_{\text{anual}}$$

sujeto a:

$$w^T \Sigma_{\text{LW, anual}} w \le \text{risk\_level}^2, \qquad \sum_{i=1}^{N} w_i = 1, \qquad 0 \le w_i \le \text{max\_weight}$$

### ¿Por qué elegí este método?

1. **Interpretación directa del parámetro `risk_level`:** la volatilidad anualizada es el estándar de la industria en gestión de inversiones y permite interpretar `risk_level` de forma transparente como una cota máxima real de riesgo (sin escalas arbitrarias).
2. **Estabilidad numérica y estadística mediante Ledoit-Wolf (2004):** Markowitz clásico con covarianza muestral sufre de error de estimación, tiende a generar matrices mal condicionadas y produce asignaciones extremas e inestables ante pequeñas perturbaciones en los retornos. El estimador analítico de **Ledoit-Wolf** contrae óptimamente la matriz de covarianza muestral $S$ hacia un objetivo estructurado ($\bar{\sigma}^2 I$, donde $\bar{\sigma}^2 = \frac{1}{N}\operatorname{tr}(S)$):
   $$\Sigma_{\text{LW}} = (1 - \hat{\alpha}) S + \hat{\alpha} \bar{\sigma}^2 I, \qquad \hat{\alpha} \in [0, 1]$$
   sin requerir hiperparámetros manuales, reduciendo el error cuadrático medio de estimación y garantizando una matriz bien condicionada y semidefinida positiva.
3. **Implementación liviana en NumPy validada contra `scikit-learn`:** la fórmula analítica de Ledoit-Wolf está implementada directamente en NumPy (evitando incluir `scikit-learn` en producción y manteniendo ligero el contenedor en Render), y validada en la suite de pruebas contra `sklearn.covariance.LedoitWolf(assume_centered=False)`:
   * Sobre `Dataset/returns.csv` ($T = 501, N = 12$):
     * Factor de *shrinkage* $\hat{\alpha}$: `0.0369230420953219` (NumPy) vs. `0.0369230420953219` (`scikit-learn`), diferencia absoluta `0.000e+00`.
     * Diferencia máxima absoluta elemento a elemento en $\Sigma_{\text{LW}}$: `0.000e+00`.
   * También validado en matrices sintéticas de distintos tamaños, incluyendo régimen de alta dimensionalidad ($N > T$) y un solo activo ($N = 1$).
4. **Resolución convexa robusta en 2 etapas (`SLSQP` con gradientes analíticos):**
   * **Etapa 1 (GMV):** se resuelve primero el Portafolio de Mínima Varianza Global sujeto a $0 \le w_i \le \text{max\_weight}$ y $\sum w_i = 1$. Si $\sigma_{\text{GMV}} > \text{risk\_level}$, el problema es matemáticamente infactible y se retorna **HTTP 422** informando la volatilidad mínima alcanzable (sin hacer *fallback* silencioso a un portafolio que incumpla el límite).
   * **Etapa 2 (Maximización de retorno):** usando $w_{\text{GMV}}$ como punto inicial factible (*warm start*), se maximiza $w^T \mu_{\text{anual}}$ sujeto a la restricción normalizada y cuadrática $1 - \frac{w^T \Sigma_{\text{LW, anual}} w}{\text{risk\_level}^2} \ge 0$, cuya derivada analítica es suave y bien escalada para cualquier orden de magnitud de `risk_level`.
5. **Verificación matemática post-optimización y redondeo seguro:**
   * Todos los cálculos internos se ejecutan en precisión `float64`.
   * Tras cada optimización se verifican convergencia del solver, finitud, $\sum w_i = 1$, límites $[0, \text{max\_weight}]$ y $\sigma_p \le \text{risk\_level}$.
   * Los pesos de respuesta se redondean a al menos **8 decimales** mediante asignación acotada de resto mayor (*largest remainder*), verificando nuevamente que tras el redondeo se preserven todas las restricciones.
   * Si el solver numérico falla o la verificación detecta una violación de tolerancia, se distingue explícitamente de la infactibilidad real devolviendo **HTTP 500** (`optimization_numerical_error`) y nunca **HTTP 422**.

---

## 2. Supuestos sobre los datos y política de validación del CSV

* **Frecuencia y anualización (`252` días hábiles/año):** la inspección de `Dataset/returns.csv` confirma retornos diarios simples en escala decimal correspondientes a días hábiles bursátiles de EE.UU. (lunes a viernes, exactamente **252 observaciones** en el año calendario completo 2024; 501 retornos válidos entre `2023-05-16` y `2025-05-14`). Con base en ello, los retornos esperados se anualizan multiplicando por `252` y la covarianza multiplicando por `252` (volatilidad por $\sqrt{252}$).
* **Retornos tal como vienen:** el servicio utiliza los retornos proporcionados en el CSV sin realizar ajustes por dividendos. No se asume ni verifica automáticamente si los datos de entrada corresponden a retornos totales (*total return*) o retornos de precio (*price return*).
* **Política explícita de valores faltantes (sin eliminación silenciosa):**
  * **Primera fila completamente vacía:** en archivos generados con `pct_change()` (como `Dataset/returns.csv`, fila `2023-05-15`), si la primera fila de datos está vacía en todos los activos, se elimina **únicamente esa fila inicial** y queda registrado en logs y en los metadatos del cargador (`dropped_leading_empty_row=True`).
  * **Valores faltantes parciales o filas vacías adicionales:** se **rechazan explícitamente con HTTP 400** (`invalid_csv`) indicando qué columnas y cuántas celdas tienen datos faltantes. El sistema no imputa ni elimina filas con faltantes parciales silenciosamente para evitar sesgar los estimadores de retorno y covarianza.
  * **Otras validaciones estrictas:** se rechazan archivos vacíos o no UTF-8, tickers duplicados, fechas inválidas o duplicadas, valores no numéricos o infinitos y series con menos de 2 observaciones válidas.

---

## 3. Arquitectura del proyecto

```text
Fintual_Test/
├── app/
│   ├── main.py                  # Factory FastAPI, configuración de logs y rutas base
│   ├── api/
│   │   └── routes.py            # POST /optimize-portfolio, GET /health y mapeo HTTP
│   ├── schemas/
│   │   └── portfolio.py         # Modelos Pydantic del contrato JSON
│   ├── services/
│   │   ├── data_loader.py       # Parseo y validación estricta del CSV de retornos
│   │   └── optimizer.py         # Ledoit-Wolf (NumPy), Markowitz 2 etapas y verificación
│   └── core/
│       └── exceptions.py        # Jerarquía de excepciones de dominio
├── tests/
│   ├── test_data_loader.py      # Tests de parseo, faltantes, duplicados y Dataset real
│   ├── test_optimizer.py        # Tests de Ledoit-Wolf vs sklearn, frontera y fallos numéricos
│   └── test_api.py              # Tests end-to-end del endpoint multipart/form-data
├── Dataset/
│   └── returns.csv              # Dataset provisto (12 ETFs US Equity, 2023-05-15 a 2025-05-14)
├── requirements.txt             # Dependencias de producción (livianas para Render)
├── requirements-dev.txt         # Dependencias de desarrollo y pruebas (incluye pytest, httpx, scikit-learn)
├── render.yaml                  # Configuración declarativa para deploy en Render
├── .python-version              # Python 3.12.6
└── pyproject.toml               # Configuración de pytest
```

### Mapa de códigos HTTP

| Código HTTP | Tipo de error (`detail.error`) | Cuándo ocurre |
| --- | --- | --- |
| `200 OK` | — | Portafolio óptimo calculado y verificado matemáticamente. |
| `400 Bad Request` | `invalid_csv` / `file_too_large` | Archivo vacío, malformado, no UTF-8, con faltantes parciales, tickers/fechas duplicadas o valores no numéricos/infinitos. |
| `422 Unprocessable Content` | `invalid_parameters` | `risk_level <= 0`, `max_weight` fuera de `(0, 1]`, o `N * max_weight < 1`. |
| `422 Unprocessable Content` | `infeasible_portfolio` | `risk_level` es menor que la volatilidad mínima alcanzable bajo `max_weight` (incluye `min_achievable_risk` en la respuesta). |
| `500 Internal Server Error` | `optimization_numerical_error` | El solver numérico no converge o falla la verificación matemática post-optimización. |

---

## 4. Resultados verificados con `Dataset/returns.csv`

Pruebas ejecutadas en vivo contra el endpoint `POST /optimize-portfolio` utilizando `Dataset/returns.csv` (`501` observaciones válidas tras remover la primera fila completamente vacía `2023-05-15`, factor de *shrinkage* Ledoit-Wolf $\hat{\alpha} = 0.03692304$) con `max_weight = 0.15`:

| `risk_level` | HTTP | Volatilidad anualizada | Retorno anualizado esperado | Suma de pesos | Máximo peso | Observación |
| ---: | :---: | ---: | ---: | ---: | ---: | --- |
| `0.05` | `422` | — | — | — | — | Infactible: `min_achievable_risk = 0.09423414` (sin *fallback*). |
| `0.10` | `200` | `10.00%` (`0.100000`) | `15.71%` | `1.00000000` | `0.15` | Frontera eficiente conservadora (15% en `BIL`, `CEMB`, `IAUM`, `FLIN`, `VUG`; 13.58% `QQQM`; 11.42% `SPY`). |
| `0.12` | `200` | `12.00%` (`0.120000`) | `18.36%` | `1.00000000` | `0.15` | Frontera eficiente intermedia (balance entre renta variable, oro y renta fija). |
| `0.15` | `200` | `15.00%` (`0.150000`) | `21.85%` | `1.00000000` | `0.15` | Mayor exposición a crecimiento/tecnología (`SPY`, `QQQM`, `VUG`, `IAUM`, `FLIN` al 15%; `FTEC` 11.41%; `XLY` 10.63%; `BIL` 2.95%). |
| `1.00` | `200` | `19.67%` (`0.196701`) | `24.69%` | `1.00000000` | `0.15` | Ejemplo del enunciado: techo de riesgo no activo; converge al portafolio de máximo retorno permitido por `max_weight = 0.15` (15% en `FTEC`, `QQQM`, `SOXX`, `VUG`, `IAUM`, `XLY` y 10% en `SPY`). |

---

## 5. Instalación, ejecución local y pruebas

### Requisitos previos
* Python `3.12` (probado con `3.12.6`).

### Instalación desde cero
```bash
# 1. Clonar el repositorio
git clone https://github.com/Felipevegaz-12/Fintual_Test.git
cd Fintual_Test

# 2. Crear entorno virtual (Python 3.12)
python -m venv .venv

# 3. Activar entorno virtual
# En Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# En Linux / macOS:
# source .venv/bin/activate

# 4. Instalar dependencias
pip install --upgrade pip

# Opción A: solo ejecución del servicio (producción)
pip install -r requirements.txt

# Opción B: desarrollo y ejecución de pruebas (incluye pytest, httpx y scikit-learn)
pip install -r requirements-dev.txt
```

### Ejecutar el servidor localmente
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### Ejemplo de solicitud `curl`
> En Windows PowerShell 5.1, utiliza `curl.exe` en lugar de `curl` (ya que `curl` es un alias de `Invoke-WebRequest`).

```bash
curl -X POST http://127.0.0.1:8000/optimize-portfolio \
  -H "Content-Type: multipart/form-data" \
  -F "file=@Dataset/returns.csv" \
  -F "risk_level=1.0" \
  -F "max_weight=0.15"
```

Respuesta (`200 OK`):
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

### Ejecutar las pruebas automatizadas
```bash
pytest
```

La suite ejecuta **54 pruebas** que cubren:
* Validación y parseo de CSV (incluyendo `Dataset/returns.csv`, faltantes parciales, filas vacías adicionales, duplicados, no numéricos, infinitos y archivos vacíos).
* Validación cruzada de Ledoit-Wolf (NumPy vs. `sklearn.covariance.LedoitWolf`).
* Frontera eficiente real, monotonicidad de retorno esperado, caso límite `risk_level == min_achievable_risk`, parámetros inválidos y riesgo imposible (`422`).
* Distinción entre fallo numérico del solver / violación de tolerancia (`500`) e infactibilidad real (`422`).
* Pruebas end-to-end del endpoint `POST /optimize-portfolio` y `GET /health`.

---

## 6. Despliegue en Render

El repositorio incluye [render.yaml](render.yaml) y [.python-version](.python-version) listos para desplegar directamente en Render:

1. Sube los cambios a GitHub (`git push -u origin main`).
2. En [Render](https://render.com), selecciona **New + → Blueprint** (o **Web Service**) y conecta el repositorio `Felipevegaz-12/Fintual_Test`.
3. Si eliges **Blueprint**, Render leerá automáticamente `render.yaml`:
   * **Build Command:** `pip install --upgrade pip && pip install -r requirements.txt`
   * **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
   * **Health Check Path:** `/health`
   * **Python Version:** `3.12.6`
4. Una vez desplegado, verifica el servicio con:
   ```bash
   curl -X POST https://<TU-SERVICIO>.onrender.com/optimize-portfolio \
     -H "Content-Type: multipart/form-data" \
     -F "file=@Dataset/returns.csv" \
     -F "risk_level=1.0" \
     -F "max_weight=0.15"
   ```
5. Actualiza la URL pública al inicio de este `README.md`.
