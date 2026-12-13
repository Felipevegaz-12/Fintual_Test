# Pregunta 2: Arquitectura del Servicio para Producción

Para disponibilizar el servicio desarrollado en la Pregunta 1 como una solución accesible para clientes, propongo una arquitectura basada en contenedores, con escalabilidad horizontal, separación de responsabilidades y servicios administrados en la nube.

Considerando que la API es stateless y realiza cálculos matriciales y optimización numérica mediante NumPy, SciPy y SLSQP, la arquitectura busca mantener un procesamiento eficiente, asegurar la disponibilidad del servicio y permitir su evolución a medida que aumente la demanda.

## 1. Arquitectura propuesta

```text
                 Clientes
             (Web / App / B2B)
                     |
                   HTTPS
                     |
                     ▼
             API Gateway / WAF
          (Autenticación y seguridad)
                     |
                     ▼
              Google Cloud Run
                (Auto-scaling)
                     |
             ┌───────┴────────┐
             ▼                ▼
       FastAPI Container  FastAPI Container
       Docker             Docker
       Python 3.12        Python 3.12
       NumPy / SciPy      NumPy / SciPy
             |                |
             └───────┬────────┘
                     |
          ┌──────────┴──────────┐
          ▼                     ▼
     PostgreSQL             Cloud Storage
     Auditoría              Archivos CSV
     Ejecuciones            Datos versionados
          |
          ▼
    Monitoreo y logs
    Cloud Monitoring
```

## 2. Componentes y tecnologías

- **API y procesamiento:** Mantendría Python 3.12 y FastAPI, encapsulados en una imagen Docker. La API continuaría encargándose de recibir los archivos CSV, validar los datos y ejecutar el optimizador de portafolios. Docker permite mantener un entorno reproducible y facilita el despliegue.
- **Seguridad y acceso:** Incorporaría un API Gateway para gestionar las solicitudes, autenticación mediante API Keys o OAuth2/JWT, límites de solicitudes (*rate limiting*) y protección del acceso a los endpoints. La comunicación se realizaría mediante HTTPS.
- **Despliegue y escalabilidad:** Utilizaría Google Cloud Run para ejecutar los contenedores Docker. Esta plataforma permite escalar horizontalmente según la demanda, sin administrar directamente servidores o nodos. Configuraría límites de CPU y memoria, concurrencia e instancias mínimas para mantener tiempos de respuesta adecuados.
- **Persistencia y auditoría:** Incorporaría PostgreSQL para registrar las ejecuciones, parámetros utilizados, fecha, versión del modelo y métricas obtenidas. Utilizaría Google Cloud Storage para almacenar archivos CSV cuando sea necesario conservar los datos originales, aplicando cifrado y políticas de retención.
- **Frontend :** Para clientes que necesiten una interfaz gráfica, desarrollaría una aplicación web con React o Next.js. Esta permitiría cargar archivos, configurar el nivel de riesgo y visualizar la distribución del portafolio y sus métricas. El frontend consumiría la API mediante HTTPS y podría desplegarse utilizando un servicio de hosting con CDN.
- **CI/CD:** Implementaría GitHub Actions para automatizar el proceso de integración y despliegue. Ante cada cambio, ejecutaría pruebas automatizadas con pytest, verificaciones de calidad y análisis de vulnerabilidades. Si las validaciones son exitosas, se construiría la imagen Docker y se desplegaría en Cloud Run.
- **Monitoreo y observabilidad:** Utilizaría Google Cloud Monitoring y Cloud Logging para supervisar disponibilidad, latencia, consumo de CPU y memoria, cantidad de solicitudes y errores. También mantendría métricas diferenciadas para respuestas 400, 422 y 500, permitiendo identificar problemas de datos, restricciones inviables o fallos internos del optimizador.

## 3. Justificación técnica

1. **Escalabilidad:** Docker y Cloud Run permiten ejecutar múltiples instancias de la API según la demanda, sin necesidad de administrar infraestructura compleja. Esto facilita atender un mayor volumen de clientes manteniendo el mismo servicio de optimización.
2. **Disponibilidad y mantenibilidad:** La separación entre API, persistencia y almacenamiento permite mantener los componentes desacoplados. Además, los servicios administrados reducen la carga operacional y facilitan el mantenimiento.
3. **Trazabilidad:** Registrar los parámetros, resultados y versiones del modelo permite reproducir optimizaciones anteriores y analizar cómo se obtuvieron determinadas asignaciones de activos.
4. **Automatización y calidad:** GitHub Actions permite validar los cambios mediante pruebas automatizadas antes de desplegar nuevas versiones, reduciendo el riesgo de introducir errores en producción.
5. **Evolución futura:** Si aumenta la complejidad de los cálculos o aparecen procesos de simulación y backtesting, incorporaría una cola de tareas, como Google Cloud Tasks, junto con workers independientes. De esta manera, las operaciones más pesadas podrían ejecutarse de forma asíncrona, devolviendo un identificador de trabajo al cliente sin bloquear las solicitudes de la API.
